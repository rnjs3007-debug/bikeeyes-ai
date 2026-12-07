from pathlib import Path
import json
import shutil
from datetime import datetime
from PIL import Image

# =========================================================
# 1. 기본 설정
# =========================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

# 입력 폴더
SPLIT_DIR = BASE_DIR / "04_split"

# 출력 폴더
YOLO_OUT_DIR = BASE_DIR / "05_datasets" / "YOLO_640"
COCO_OUT_DIR = BASE_DIR / "05_datasets" / "COCO_640"
COCO_ANN_DIR = COCO_OUT_DIR / "annotations"

# 로그 폴더
LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"make_640_all_classes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# 처리 split
SPLITS = ["train", "val", "test"]

# 이미지 확장자
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

# 640x640 crop 크기
CROP_SIZE = 640

# 기존 산출물 삭제 여부
# True: YOLO_640 / COCO_640 기존 결과를 정리하고 새로 생성
# False: 기존 결과를 남긴 채 생성 시도
CLEAR_EXISTING_OUTPUTS = True

# 클래스 정보
# YOLO class_id는 0부터 시작
# COCO category_id는 1부터 시작
CLASS_INFO = {
    "00_manhole": {
        "yolo_id": 0,
        "coco_id": 1,
        "name": "manhole",
    },
    "01_pothole": {
        "yolo_id": 1,
        "coco_id": 2,
        "name": "pothole",
    },
    "02_flood_area": {
        "yolo_id": 2,
        "coco_id": 3,
        "name": "flood_area",
    },
    "03_box": {
        "yolo_id": 3,
        "coco_id": 4,
        "name": "box",
    },
    "04_water_container": {
        "yolo_id": 4,
        "coco_id": 5,
        "name": "water_container",
    },
    "05_kickboard": {
        "yolo_id": 5,
        "coco_id": 6,
        "name": "kickboard",
    },
    "06_trash_pile": {
        "yolo_id": 6,
        "coco_id": 7,
        "name": "trash_pile",
    },
}

# split별 클래스당 기대 수량
EXPECTED_PER_CLASS = {
    "train": 14000,
    "val": 4000,
    "test": 2000,
}

# split별 전체 기대 수량
EXPECTED_TOTAL = {
    "train": 98000,
    "val": 28000,
    "test": 14000,
}


# =========================================================
# 2. 로그 함수
# =========================================================

def log(message):
    text = str(message)
    print(text, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# =========================================================
# 3. 기존 출력 정리
# =========================================================

def clear_existing_outputs():
    """
    기존 YOLO_640 / COCO_640 산출물을 정리한다.
    04_split 원본은 절대 건드리지 않는다.
    """

    if not CLEAR_EXISTING_OUTPUTS:
        log("기존 출력 정리: 비활성화")
        return

    log("=" * 80)
    log("기존 YOLO_640 / COCO_640 산출물 정리 시작")
    log("=" * 80)

    targets = [
        YOLO_OUT_DIR / "images",
        YOLO_OUT_DIR / "labels",
        YOLO_OUT_DIR / "data.yaml",
        COCO_ANN_DIR,
    ]

    for target in targets:
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
                log(f"삭제 완료 폴더: {target}")
            else:
                target.unlink()
                log(f"삭제 완료 파일: {target}")

    log("기존 출력 정리 완료")
    log("=" * 80)


# =========================================================
# 4. 출력 폴더 생성
# =========================================================

def create_output_folders():
    for split_name in SPLITS:
        (YOLO_OUT_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (YOLO_OUT_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    COCO_ANN_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 5. JSON 안전 읽기
# =========================================================

def load_json_safe(json_path):
    """
    공공데이터 JSON 인코딩 오류 방지용.
    utf-8, utf-8-sig, cp949, euc-kr 순서로 읽기 시도.
    """

    encodings = ["utf-8", "utf-8-sig", "cp949", "euc-kr"]
    last_error = None

    for enc in encodings:
        try:
            with open(json_path, "r", encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError as e:
            last_error = e
        except json.JSONDecodeError as e:
            last_error = e

    raise RuntimeError(f"JSON 파일을 읽을 수 없습니다: {json_path}\n마지막 오류: {last_error}")


# =========================================================
# 6. 이미지 파일 수집
# =========================================================

def get_image_files(image_dir):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return sorted(image_files)


# =========================================================
# 7. 가장 큰 bbox 1개 선택
# =========================================================

def select_largest_annotation(annotations):
    """
    이미지 1장에 객체가 여러 개 있으면 bbox 면적이 가장 큰 객체 1개만 선택한다.
    """

    valid = []

    for ann in annotations:
        bbox = ann.get("bbox")

        if bbox is None or len(bbox) != 4:
            continue

        try:
            x, y, w, h = map(float, bbox)
        except Exception:
            continue

        if w <= 1 or h <= 1:
            continue

        area = w * h
        valid.append((area, ann))

    if not valid:
        return None

    valid.sort(key=lambda item: item[0], reverse=True)
    return valid[0][1]


# =========================================================
# 8. bbox 중심 기준 640x640 crop 영역 계산
# =========================================================

def compute_crop_box(bbox, image_width, image_height, crop_size=640):
    """
    원본 bbox 중심 기준으로 640x640 crop 영역을 계산한다.
    이미지 가장자리에서는 crop 영역이 이미지 밖으로 나가지 않도록 보정한다.
    """

    x, y, w, h = map(float, bbox)

    center_x = x + w / 2
    center_y = y + h / 2

    crop_left = center_x - crop_size / 2
    crop_top = center_y - crop_size / 2

    if image_width >= crop_size:
        crop_left = max(0, min(crop_left, image_width - crop_size))
    else:
        crop_left = 0

    if image_height >= crop_size:
        crop_top = max(0, min(crop_top, image_height - crop_size))
    else:
        crop_top = 0

    crop_left = int(round(crop_left))
    crop_top = int(round(crop_top))

    crop_right = crop_left + crop_size
    crop_bottom = crop_top + crop_size

    return crop_left, crop_top, crop_right, crop_bottom


# =========================================================
# 9. crop 후 bbox 재계산
# =========================================================

def recalc_bbox_after_crop(bbox, crop_left, crop_top, crop_size=640):
    """
    원본 bbox [x, y, w, h]를 640x640 crop 이미지 기준 좌표로 변환한다.
    crop 경계 밖으로 나간 부분은 0~640 내부로 clipping한다.
    """

    x, y, w, h = map(float, bbox)

    x1 = x - crop_left
    y1 = y - crop_top
    x2 = x1 + w
    y2 = y1 + h

    x1 = max(0.0, min(x1, crop_size))
    y1 = max(0.0, min(y1, crop_size))
    x2 = max(0.0, min(x2, crop_size))
    y2 = max(0.0, min(y2, crop_size))

    new_w = x2 - x1
    new_h = y2 - y1

    if new_w <= 1 or new_h <= 1:
        return None

    return [x1, y1, new_w, new_h]


# =========================================================
# 10. YOLO 라벨 변환
# =========================================================

def bbox_to_yolo_line(class_id, bbox, crop_size=640):
    """
    crop 기준 bbox [x, y, w, h]를 YOLO 형식으로 변환한다.

    YOLO:
    class_id x_center y_center width height

    좌표는 모두 0~1 정규화 값.
    """

    x, y, w, h = bbox

    x_center = x + w / 2
    y_center = y + h / 2

    x_center_norm = x_center / crop_size
    y_center_norm = y_center / crop_size
    w_norm = w / crop_size
    h_norm = h / crop_size

    values = [x_center_norm, y_center_norm, w_norm, h_norm]

    for v in values:
        if v < 0 or v > 1:
            return None

    return (
        f"{class_id} "
        f"{x_center_norm:.6f} "
        f"{y_center_norm:.6f} "
        f"{w_norm:.6f} "
        f"{h_norm:.6f}"
    )


# =========================================================
# 11. 이미지 crop
# =========================================================

def crop_image_to_640(image, crop_box, crop_size=640):
    """
    원본 이미지에서 640x640 crop을 수행한다.
    원본이 640보다 작은 예외 상황이면 검은 배경 canvas에 붙인다.
    """

    crop_left, crop_top, crop_right, crop_bottom = crop_box

    image_width, image_height = image.size

    if image_width >= crop_size and image_height >= crop_size:
        return image.crop((crop_left, crop_top, crop_right, crop_bottom))

    canvas = Image.new("RGB", (crop_size, crop_size), (0, 0, 0))
    canvas.paste(image, (0, 0))
    return canvas


# =========================================================
# 12. split 하나 전체 처리
# =========================================================

def process_split(split_name):
    log("=" * 80)
    log(f"[{split_name}] 7개 클래스 640x640 데이터셋 생성 시작")
    log("=" * 80)

    out_image_dir = YOLO_OUT_DIR / "images" / split_name
    out_label_dir = YOLO_OUT_DIR / "labels" / split_name

    coco_images = []
    coco_annotations = []

    image_id = 1
    annotation_id = 1

    split_created = 0
    split_skipped = 0

    class_results = {}

    for class_folder, class_info in CLASS_INFO.items():
        yolo_class_id = class_info["yolo_id"]
        coco_category_id = class_info["coco_id"]
        class_name = class_info["name"]

        log("")
        log("-" * 80)
        log(f"[{split_name}] 클래스 처리 시작: {class_folder} / {class_name}")
        log("-" * 80)

        src_image_dir = SPLIT_DIR / split_name / class_folder / "images"
        src_json_dir = SPLIT_DIR / split_name / class_folder / "annotations_json"

        image_files = get_image_files(src_image_dir)
        json_files = list(src_json_dir.glob("*.json"))

        image_dict = {p.stem: p for p in image_files}
        json_dict = {p.stem: p for p in json_files}

        matched_names = sorted(set(image_dict.keys()) & set(json_dict.keys()))

        log(f"입력 이미지 수: {len(image_files)}")
        log(f"입력 JSON 수: {len(json_files)}")
        log(f"매칭 수: {len(matched_names)}")
        log(f"기대 수: {EXPECTED_PER_CLASS[split_name]}")

        class_created = 0
        class_skipped = 0

        for idx, name in enumerate(matched_names, start=1):
            image_path = image_dict[name]
            json_path = json_dict[name]

            try:
                data = load_json_safe(json_path)

                annotations = data.get("annotation", [])
                selected_ann = select_largest_annotation(annotations)

                if selected_ann is None:
                    class_skipped += 1
                    split_skipped += 1
                    continue

                bbox = selected_ann["bbox"]

                image = Image.open(image_path).convert("RGB")
                image_width, image_height = image.size

                crop_box = compute_crop_box(
                    bbox=bbox,
                    image_width=image_width,
                    image_height=image_height,
                    crop_size=CROP_SIZE
                )

                cropped_image = crop_image_to_640(
                    image=image,
                    crop_box=crop_box,
                    crop_size=CROP_SIZE
                )

                crop_left, crop_top, _, _ = crop_box

                new_bbox = recalc_bbox_after_crop(
                    bbox=bbox,
                    crop_left=crop_left,
                    crop_top=crop_top,
                    crop_size=CROP_SIZE
                )

                if new_bbox is None:
                    class_skipped += 1
                    split_skipped += 1
                    continue

                yolo_line = bbox_to_yolo_line(
                    class_id=yolo_class_id,
                    bbox=new_bbox,
                    crop_size=CROP_SIZE
                )

                if yolo_line is None:
                    class_skipped += 1
                    split_skipped += 1
                    continue

                # 파일명 규칙:
                # split_클래스폴더_순번_원본파일명_crop640.jpg
                new_stem = f"{split_name}_{class_folder}_{idx:06d}_{name}_crop640"
                new_image_name = f"{new_stem}.jpg"
                new_label_name = f"{new_stem}.txt"

                out_image_path = out_image_dir / new_image_name
                out_label_path = out_label_dir / new_label_name

                # 이미지 저장
                cropped_image.save(out_image_path, quality=90)

                # YOLO txt 저장
                with open(out_label_path, "w", encoding="utf-8") as f:
                    f.write(yolo_line)

                # COCO images
                # COCO file_name은 파일명만 저장
                coco_images.append({
                    "id": image_id,
                    "file_name": new_image_name,
                    "width": CROP_SIZE,
                    "height": CROP_SIZE
                })

                x, y, w, h = new_bbox

                # COCO annotations
                coco_annotations.append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": coco_category_id,
                    "bbox": [round(x, 3), round(y, 3), round(w, 3), round(h, 3)],
                    "area": round(w * h, 3),
                    "iscrowd": 0
                })

                image_id += 1
                annotation_id += 1

                class_created += 1
                split_created += 1

                if idx % 1000 == 0:
                    log(
                        f"{class_folder} 진행: {idx} / {len(matched_names)} "
                        f"| 생성: {class_created} | 건너뜀: {class_skipped}"
                    )

            except Exception as e:
                class_skipped += 1
                split_skipped += 1

                log("[오류 발생 - 해당 파일 건너뜀]")
                log(f"이미지: {image_path}")
                log(f"JSON: {json_path}")
                log(f"오류: {e}")
                continue

        class_results[class_folder] = {
            "created": class_created,
            "skipped": class_skipped,
            "expected": EXPECTED_PER_CLASS[split_name],
        }

        log(f"{class_folder} 결과 | 생성: {class_created} | 건너뜀: {class_skipped}")

    # COCO JSON 저장
    coco_data = {
        "info": {
            "description": f"Hanium Bike Road Dataset 640 crop - {split_name}",
            "version": "all_classes_640",
            "year": 2026
        },
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [
            {
                "id": info["coco_id"],
                "name": info["name"],
                "supercategory": "road_hazard"
            }
            for _, info in CLASS_INFO.items()
        ]
    }

    coco_json_path = COCO_ANN_DIR / f"{split_name}.json"

    with open(coco_json_path, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)

    log("")
    log("=" * 80)
    log(f"[{split_name}] 전체 결과")
    log(f"생성 이미지 수: {split_created}")
    log(f"생성 YOLO txt 수: {split_created}")
    log(f"COCO images 수: {len(coco_images)}")
    log(f"COCO annotations 수: {len(coco_annotations)}")
    log(f"건너뛴 수: {split_skipped}")
    log(f"COCO JSON: {coco_json_path}")
    log("=" * 80)

    return {
        "split": split_name,
        "created": split_created,
        "skipped": split_skipped,
        "expected": EXPECTED_TOTAL[split_name],
        "class_results": class_results,
        "coco_json_path": coco_json_path,
    }


# =========================================================
# 13. data.yaml 생성
# =========================================================

def create_data_yaml():
    data_yaml_path = YOLO_OUT_DIR / "data.yaml"

    yaml_text = f"""path: {YOLO_OUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 7

names:
  0: manhole
  1: pothole
  2: flood_area
  3: box
  4: water_container
  5: kickboard
  6: trash_pile
"""

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    log("")
    log(f"data.yaml 생성 완료: {data_yaml_path}")


# =========================================================
# 14. YOLO 라벨 수 검증
# =========================================================

def count_files(directory, extensions):
    count = 0
    for ext in extensions:
        count += len(list(directory.glob(f"*{ext}")))
    return count


def verify_yolo_outputs(results):
    log("")
    log("=" * 80)
    log("YOLO_640 최종 검증")
    log("=" * 80)

    all_ok = True

    for result in results:
        split_name = result["split"]
        expected = result["expected"]

        image_dir = YOLO_OUT_DIR / "images" / split_name
        label_dir = YOLO_OUT_DIR / "labels" / split_name

        image_count = count_files(image_dir, [".jpg", ".jpeg", ".png"])
        label_count = count_files(label_dir, [".txt"])

        ok = (
            image_count == label_count
            and image_count == expected
        )

        if not ok:
            all_ok = False

        log(
            f"{split_name} | "
            f"기대값: {expected} | "
            f"이미지: {image_count} | "
            f"YOLO txt: {label_count} | "
            f"건너뜀: {result['skipped']} | "
            f"{'정상' if ok else '확인 필요'}"
        )

        for class_folder, class_result in result["class_results"].items():
            class_ok = class_result["created"] == class_result["expected"]

            if not class_ok:
                all_ok = False

            log(
                f"  - {class_folder} | "
                f"기대값: {class_result['expected']} | "
                f"생성: {class_result['created']} | "
                f"건너뜀: {class_result['skipped']} | "
                f"{'정상' if class_ok else '확인 필요'}"
            )

    data_yaml_path = YOLO_OUT_DIR / "data.yaml"

    if data_yaml_path.exists():
        log(f"data.yaml 존재: 정상")
    else:
        log(f"data.yaml 존재: 확인 필요")
        all_ok = False

    if all_ok:
        log("YOLO_640 최종 검증 결과: 정상")
    else:
        log("YOLO_640 최종 검증 결과: 확인 필요")

    log("=" * 80)

    return all_ok


# =========================================================
# 15. COCO JSON 검증
# =========================================================

def verify_coco_outputs():
    log("")
    log("=" * 80)
    log("COCO_640 최종 검증")
    log("=" * 80)

    all_ok = True

    for split_name in SPLITS:
        coco_path = COCO_ANN_DIR / f"{split_name}.json"
        expected = EXPECTED_TOTAL[split_name]

        if not coco_path.exists():
            log(f"{split_name}.json 없음: 확인 필요")
            all_ok = False
            continue

        with open(coco_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        images = coco_data.get("images", [])
        annotations = coco_data.get("annotations", [])
        categories = coco_data.get("categories", [])

        image_ids = {img["id"] for img in images}
        annotation_image_ids = {ann["image_id"] for ann in annotations}

        missing_image_ref = annotation_image_ids - image_ids

        image_count = len(images)
        annotation_count = len(annotations)
        category_count = len(categories)

        bbox_error_count = 0
        category_error_count = 0
        path_style_warning_count = 0

        valid_coco_category_ids = {info["coco_id"] for _, info in CLASS_INFO.items()}

        for img in images:
            if img.get("width") != CROP_SIZE or img.get("height") != CROP_SIZE:
                bbox_error_count += 1

            # 최종 규칙: file_name은 파일명만 저장한다.
            # / 또는 \ 가 들어가 있으면 경로가 섞인 것으로 판단
            file_name = img.get("file_name", "")
            if "/" in file_name or "\\" in file_name:
                path_style_warning_count += 1

        for ann in annotations:
            bbox = ann.get("bbox")
            category_id = ann.get("category_id")

            if category_id not in valid_coco_category_ids:
                category_error_count += 1

            if bbox is None or len(bbox) != 4:
                bbox_error_count += 1
                continue

            x, y, w, h = bbox

            if w <= 1 or h <= 1:
                bbox_error_count += 1
                continue

            if x < 0 or y < 0 or x + w > CROP_SIZE + 0.01 or y + h > CROP_SIZE + 0.01:
                bbox_error_count += 1

        ok = (
            image_count == expected
            and annotation_count == expected
            and category_count == 7
            and len(missing_image_ref) == 0
            and bbox_error_count == 0
            and category_error_count == 0
            and path_style_warning_count == 0
        )

        if not ok:
            all_ok = False

        log(
            f"{split_name}.json | "
            f"기대값: {expected} | "
            f"images: {image_count} | "
            f"annotations: {annotation_count} | "
            f"categories: {category_count} | "
            f"bbox 오류: {bbox_error_count} | "
            f"category 오류: {category_error_count} | "
            f"image_id 참조 오류: {len(missing_image_ref)} | "
            f"file_name 경로 포함: {path_style_warning_count} | "
            f"{'정상' if ok else '확인 필요'}"
        )

    if all_ok:
        log("COCO_640 최종 검증 결과: 정상")
    else:
        log("COCO_640 최종 검증 결과: 확인 필요")

    log("=" * 80)

    return all_ok


# =========================================================
# 16. 전체 실행
# =========================================================

def main():
    log("=" * 80)
    log("7개 클래스 전체 640x640 YOLO/COCO 데이터셋 생성 시작")
    log("=" * 80)
    log(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"로그 파일: {LOG_FILE}")
    log(f"입력 폴더: {SPLIT_DIR}")
    log(f"YOLO 출력 폴더: {YOLO_OUT_DIR}")
    log(f"COCO 출력 폴더: {COCO_OUT_DIR}")
    log(f"기존 출력 정리 여부: {CLEAR_EXISTING_OUTPUTS}")
    log("")

    clear_existing_outputs()
    create_output_folders()

    results = []

    for split_name in SPLITS:
        result = process_split(split_name)
        results.append(result)

    create_data_yaml()

    yolo_ok = verify_yolo_outputs(results)
    coco_ok = verify_coco_outputs()

    log("")
    log("=" * 80)
    log("최종 완료 요약")
    log("=" * 80)

    if yolo_ok and coco_ok:
        log("전체 결과: 정상")
        log("YOLO_640 / COCO_640 데이터셋이 정상 생성되었습니다.")
    else:
        log("전체 결과: 확인 필요")
        log("위 로그에서 확인 필요 항목을 먼저 점검하세요.")

    log(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)


if __name__ == "__main__":
    main()