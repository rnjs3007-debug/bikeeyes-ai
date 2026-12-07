from pathlib import Path
import json
from datetime import datetime
from PIL import Image

# =========================================================
# 1. 기본 설정
# =========================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

# 입력 폴더
SPLIT_DIR = BASE_DIR / "04_split"

# 출력 폴더
# 0번 클래스 결과를 최종 폴더인 YOLO_640 / COCO_640 안에 바로 생성
YOLO_OUT_DIR = BASE_DIR / "05_datasets" / "YOLO_640"
COCO_OUT_DIR = BASE_DIR / "05_datasets" / "COCO_640"
COCO_ANN_DIR = COCO_OUT_DIR / "annotations"

# 로그 폴더
LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"make_640_class00_full_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# 처리 대상
SPLITS = ["train", "val", "test"]

CLASS_FOLDER = "00_manhole"
CLASS_NAME = "manhole"

# YOLO는 0부터 시작
YOLO_CLASS_ID = 0

# COCO는 보통 category_id를 1부터 시작시키는 경우가 많음
COCO_CATEGORY_ID = 1

CROP_SIZE = 640

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

EXPECTED_COUNTS = {
    "train": 14000,
    "val": 4000,
    "test": 2000,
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
# 3. JSON 안전 읽기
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
# 4. 이미지 파일 수집
# =========================================================

def get_image_files(image_dir):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return sorted(image_files)


# =========================================================
# 5. 여러 객체 중 가장 큰 bbox 1개 선택
# =========================================================

def select_largest_annotation(annotations):
    """
    이미지 1장에 annotation이 여러 개 있을 경우,
    bbox 면적이 가장 큰 객체 1개만 선택한다.

    교수님 피드백:
    - 이미지 1장당 객체가 2개 이상이면 1개만 살림
    - 기준: 가장 큰 bbox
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
# 6. bbox 중심 기준 640x640 crop 영역 계산
# =========================================================

def compute_crop_box(bbox, image_width, image_height, crop_size=640):
    """
    원본 bbox 중심을 기준으로 640x640 crop 영역을 계산한다.
    이미지 가장자리에서는 crop 영역이 이미지 밖으로 나가지 않도록 보정한다.
    """

    x, y, w, h = map(float, bbox)

    center_x = x + w / 2
    center_y = y + h / 2

    crop_left = center_x - crop_size / 2
    crop_top = center_y - crop_size / 2

    # 가로 방향 보정
    if image_width >= crop_size:
        crop_left = max(0, min(crop_left, image_width - crop_size))
    else:
        crop_left = 0

    # 세로 방향 보정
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
# 7. crop 후 bbox 좌표 재계산
# =========================================================

def recalc_bbox_after_crop(bbox, crop_left, crop_top, crop_size=640):
    """
    원본 bbox [x, y, w, h]를 640x640 crop 이미지 기준 좌표로 변환한다.
    crop 영역 밖으로 나간 부분은 0~640 내부로 clipping한다.
    """

    x, y, w, h = map(float, bbox)

    # 원본 bbox 좌표에서 crop 시작점을 빼서 crop 이미지 기준 좌표로 변경
    x1 = x - crop_left
    y1 = y - crop_top
    x2 = x1 + w
    y2 = y1 + h

    # 640x640 crop 이미지 내부로 clipping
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
# 8. YOLO txt 라벨 생성
# =========================================================

def bbox_to_yolo_line(class_id, bbox, crop_size=640):
    """
    crop 기준 bbox [x, y, w, h]를 YOLO 형식으로 변환한다.

    YOLO 형식:
    class_id x_center y_center width height

    좌표는 모두 0~1 사이 정규화 값.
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
# 9. 이미지 crop
# =========================================================

def crop_image_to_640(image, crop_box, crop_size=640):
    """
    원본 이미지에서 640x640 crop을 수행한다.
    일반적으로 원본 이미지가 640보다 크므로 image.crop을 사용한다.

    혹시 원본 이미지가 640보다 작은 예외가 있을 경우,
    검은 배경 640x640 canvas에 원본을 붙인다.
    """

    crop_left, crop_top, crop_right, crop_bottom = crop_box

    image_width, image_height = image.size

    # 일반적인 경우
    if image_width >= crop_size and image_height >= crop_size:
        return image.crop((crop_left, crop_top, crop_right, crop_bottom))

    # 예외 상황: 원본 이미지가 640보다 작은 경우
    canvas = Image.new("RGB", (crop_size, crop_size), (0, 0, 0))
    canvas.paste(image, (0, 0))
    return canvas


# =========================================================
# 10. split 하나 처리
# =========================================================

def process_split(split_name):
    log("=" * 80)
    log(f"0번 클래스 전체 640x640 생성 시작: {split_name}")
    log("=" * 80)

    src_image_dir = SPLIT_DIR / split_name / CLASS_FOLDER / "images"
    src_json_dir = SPLIT_DIR / split_name / CLASS_FOLDER / "annotations_json"

    out_image_dir = YOLO_OUT_DIR / "images" / split_name
    out_label_dir = YOLO_OUT_DIR / "labels" / split_name

    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    COCO_ANN_DIR.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(src_image_dir)
    json_files = list(src_json_dir.glob("*.json"))

    image_dict = {p.stem: p for p in image_files}
    json_dict = {p.stem: p for p in json_files}

    matched_names = sorted(set(image_dict.keys()) & set(json_dict.keys()))

    log(f"입력 이미지 수: {len(image_files)}")
    log(f"입력 JSON 수: {len(json_files)}")
    log(f"매칭 수: {len(matched_names)}")
    log(f"기대 처리 수: {EXPECTED_COUNTS[split_name]}")
    log("")

    coco_images = []
    coco_annotations = []

    created_count = 0
    skipped_count = 0

    image_id = 1
    annotation_id = 1

    for idx, name in enumerate(matched_names, start=1):
        image_path = image_dict[name]
        json_path = json_dict[name]

        try:
            data = load_json_safe(json_path)

            annotations = data.get("annotation", [])
            selected_ann = select_largest_annotation(annotations)

            if selected_ann is None:
                skipped_count += 1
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
                skipped_count += 1
                continue

            yolo_line = bbox_to_yolo_line(
                class_id=YOLO_CLASS_ID,
                bbox=new_bbox,
                crop_size=CROP_SIZE
            )

            if yolo_line is None:
                skipped_count += 1
                continue

            # 파일명 중복 방지
            new_stem = f"{split_name}_{CLASS_FOLDER}_{idx:06d}_{name}_crop640"
            new_image_name = f"{new_stem}.jpg"
            new_label_name = f"{new_stem}.txt"

            out_image_path = out_image_dir / new_image_name
            out_label_path = out_label_dir / new_label_name

            # 640x640 이미지 저장
            cropped_image.save(out_image_path, quality=90)

            # YOLO txt 저장
            with open(out_label_path, "w", encoding="utf-8") as f:
                f.write(yolo_line)

            # COCO image 정보
            coco_images.append({
                "id": image_id,
                "file_name": f"../YOLO_640/images/{split_name}/{new_image_name}",
                "width": CROP_SIZE,
                "height": CROP_SIZE
            })

            x, y, w, h = new_bbox

            # COCO annotation 정보
            coco_annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": COCO_CATEGORY_ID,
                "bbox": [round(x, 3), round(y, 3), round(w, 3), round(h, 3)],
                "area": round(w * h, 3),
                "iscrowd": 0
            })

            created_count += 1
            image_id += 1
            annotation_id += 1

            if idx % 1000 == 0:
                log(f"{split_name} 처리 진행: {idx} / {len(matched_names)} | 생성: {created_count}")

        except Exception as e:
            skipped_count += 1
            log("[오류 발생 - 해당 파일 건너뜀]")
            log(f"이미지: {image_path}")
            log(f"JSON: {json_path}")
            log(f"오류: {e}")
            continue

    # COCO JSON 생성
    coco_data = {
        "info": {
            "description": f"Hanium Bike Road Dataset 640 crop - class 00 {CLASS_NAME}",
            "version": "class00_full",
            "year": 2026
        },
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [
            {
                "id": COCO_CATEGORY_ID,
                "name": CLASS_NAME,
                "supercategory": "road_hazard"
            }
        ]
    }

    coco_json_path = COCO_ANN_DIR / f"{split_name}.json"

    with open(coco_json_path, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)

    log("")
    log(f"{split_name} 결과")
    log(f"생성 이미지 수: {created_count}")
    log(f"생성 YOLO txt 수: {created_count}")
    log(f"COCO annotation 수: {len(coco_annotations)}")
    log(f"건너뛴 수: {skipped_count}")
    log(f"COCO JSON: {coco_json_path}")

    return {
        "split": split_name,
        "created": created_count,
        "skipped": skipped_count,
        "expected": EXPECTED_COUNTS[split_name]
    }


# =========================================================
# 11. data.yaml 생성
# =========================================================

def create_data_yaml():
    """
    현재는 0번 클래스만 생성하므로 nc: 1로 생성한다.

    나중에 전체 7개 클래스 생성 코드에서는
    nc: 7로 다시 덮어쓰기 해야 한다.
    """

    data_yaml_path = YOLO_OUT_DIR / "data.yaml"

    yaml_text = f"""path: {YOLO_OUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 1

names:
  0: manhole
"""

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    log("")
    log(f"data.yaml 생성 완료: {data_yaml_path}")


# =========================================================
# 12. 최종 검증
# =========================================================

def verify_outputs(results):
    log("")
    log("=" * 80)
    log("0번 클래스 전체 640x640 최종 검증")
    log("=" * 80)

    all_ok = True

    for result in results:
        split_name = result["split"]

        image_dir = YOLO_OUT_DIR / "images" / split_name
        label_dir = YOLO_OUT_DIR / "labels" / split_name
        coco_path = COCO_ANN_DIR / f"{split_name}.json"

        image_count = len(list(image_dir.glob("*.jpg")))
        label_count = len(list(label_dir.glob("*.txt")))

        expected = result["expected"]

        ok = (
            image_count == label_count
            and image_count == expected
            and coco_path.exists()
        )

        if not ok:
            all_ok = False

        log(
            f"{split_name} | "
            f"기대값: {expected} | "
            f"이미지: {image_count} | "
            f"YOLO txt: {label_count} | "
            f"COCO JSON 존재: {coco_path.exists()} | "
            f"건너뜀: {result['skipped']} | "
            f"{'정상' if ok else '확인 필요'}"
        )

    data_yaml_path = YOLO_OUT_DIR / "data.yaml"
    log(f"data.yaml 존재: {data_yaml_path.exists()}")

    if all_ok and data_yaml_path.exists():
        log("최종 검증 결과: 정상")
    else:
        log("최종 검증 결과: 확인 필요")

    log("=" * 80)


# =========================================================
# 13. 전체 실행
# =========================================================

def main():
    log("=" * 80)
    log("0번 클래스 manhole 전체 640x640 crop YOLO/COCO 생성 시작")
    log("=" * 80)
    log(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"로그 파일: {LOG_FILE}")
    log("")

    results = []

    for split_name in SPLITS:
        result = process_split(split_name)
        results.append(result)

    create_data_yaml()
    verify_outputs(results)

    log("")
    log("0번 클래스 manhole 전체 640x640 crop YOLO/COCO 생성 완료")
    log(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()