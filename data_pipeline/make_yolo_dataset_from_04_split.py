# 처음 취소본입니다!!!!!!!!!!!!!!!!!!!!

from pathlib import Path
import json
from datetime import datetime

# =========================================================
# 1. 기본 경로 설정
# =========================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

SPLIT_DIR = BASE_DIR / "04_split"
YOLO_DIR = BASE_DIR / "05_datasets" / "YOLO"

YOLO_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

SPLITS = ["train", "val", "test"]

# 폴더명과 class_id 매핑
CLASS_INFO = {
    "00_manhole": {
        "id": 0,
        "name": "manhole",
    },
    "01_pothole": {
        "id": 1,
        "name": "pothole",
    },
    "02_flood_area": {
        "id": 2,
        "name": "flood_area",
    },
    "03_box": {
        "id": 3,
        "name": "box",
    },
    "04_water_container": {
        "id": 4,
        "name": "water_container",
    },
    "05_kickboard": {
        "id": 5,
        "name": "kickboard",
    },
    "06_trash_pile": {
        "id": 6,
        "name": "trash_pile",
    },
}

# 로그 저장 위치
LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"make_yolo_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"


# =========================================================
# 2. 로그 함수
# =========================================================

def log(message):
    text = str(message)
    print(text, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# =========================================================
# 3. JSON 안전 읽기 함수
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
# 4. 이미지 파일 수집 함수
# =========================================================

def get_image_files(image_dir):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return image_files


# =========================================================
# 5. bbox 변환 함수
# =========================================================

def convert_bbox_to_yolo(bbox, image_width, image_height):
    """
    기존 JSON bbox:
    [x, y, width, height] - 픽셀 좌표

    YOLO bbox:
    x_center y_center width height - 0~1 정규화 좌표
    """

    x, y, w, h = bbox

    # bbox 우측/하단 좌표
    x1 = float(x)
    y1 = float(y)
    x2 = float(x) + float(w)
    y2 = float(y) + float(h)

    # 이미지 밖으로 나간 bbox는 이미지 내부로 보정
    x1 = max(0.0, min(x1, image_width))
    y1 = max(0.0, min(y1, image_height))
    x2 = max(0.0, min(x2, image_width))
    y2 = max(0.0, min(y2, image_height))

    # 보정 후 너비/높이 재계산
    box_w = x2 - x1
    box_h = y2 - y1

    # 너무 작거나 잘못된 bbox는 제외
    if box_w <= 1 or box_h <= 1:
        return None

    x_center = x1 + box_w / 2
    y_center = y1 + box_h / 2

    x_center_norm = x_center / image_width
    y_center_norm = y_center / image_height
    width_norm = box_w / image_width
    height_norm = box_h / image_height

    # YOLO는 0~1 사이 값이어야 함
    values = [
        x_center_norm,
        y_center_norm,
        width_norm,
        height_norm,
    ]

    for v in values:
        if v < 0 or v > 1:
            return None

    return x_center_norm, y_center_norm, width_norm, height_norm


# =========================================================
# 6. split 하나 처리 함수
# =========================================================

def process_split(split_name):
    log("=" * 80)
    log(f"YOLO 변환 시작: {split_name}")
    log("=" * 80)

    split_image_list = []

    total_images = 0
    total_jsons = 0
    total_labels = 0
    total_objects = 0
    skipped_no_json = 0
    skipped_invalid_bbox = 0

    for class_folder, info in CLASS_INFO.items():
        class_id = info["id"]

        image_dir = SPLIT_DIR / split_name / class_folder / "images"
        json_dir = SPLIT_DIR / split_name / class_folder / "annotations_json"
        label_dir = SPLIT_DIR / split_name / class_folder / "labels"

        label_dir.mkdir(parents=True, exist_ok=True)

        image_files = get_image_files(image_dir)
        json_files = list(json_dir.glob("*.json"))

        image_dict = {p.stem: p for p in image_files}
        json_dict = {p.stem: p for p in json_files}

        matched_names = sorted(set(image_dict.keys()) & set(json_dict.keys()))

        log("")
        log(f"[{split_name}] {class_folder}")
        log(f"이미지 수: {len(image_files)}")
        log(f"JSON 수: {len(json_files)}")
        log(f"매칭 수: {len(matched_names)}")

        total_images += len(image_files)
        total_jsons += len(json_files)

        class_label_count = 0
        class_object_count = 0

        for idx, name in enumerate(matched_names, start=1):
            image_path = image_dict[name]
            json_path = json_dict[name]

            label_path = label_dir / f"{name}.txt"

            try:
                data = load_json_safe(json_path)

                image_width = data["images"]["width"]
                image_height = data["images"]["height"]

                yolo_lines = []

                for ann in data.get("annotation", []):
                    bbox = ann.get("bbox")

                    if bbox is None or len(bbox) != 4:
                        skipped_invalid_bbox += 1
                        continue

                    converted = convert_bbox_to_yolo(
                        bbox=bbox,
                        image_width=image_width,
                        image_height=image_height
                    )

                    if converted is None:
                        skipped_invalid_bbox += 1
                        continue

                    x_center, y_center, box_w, box_h = converted

                    line = (
                        f"{class_id} "
                        f"{x_center:.6f} "
                        f"{y_center:.6f} "
                        f"{box_w:.6f} "
                        f"{box_h:.6f}"
                    )

                    yolo_lines.append(line)

                # 객체가 하나도 없으면 빈 txt가 되므로 학습 오류 가능
                # 이 데이터셋은 객체 탐지 데이터라 보통 annotation이 있어야 정상
                if len(yolo_lines) == 0:
                    skipped_invalid_bbox += 1
                    continue

                with open(label_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(yolo_lines))

                # YOLO 이미지 목록에는 실제 이미지 경로를 기록
                # Windows 경로 역슬래시 문제 방지를 위해 / 형태로 저장
                split_image_list.append(image_path.as_posix())

                class_label_count += 1
                class_object_count += len(yolo_lines)

                if idx % 3000 == 0:
                    log(f"{class_folder} 변환 진행: {idx} / {len(matched_names)}")

            except Exception as e:
                log("[오류 발생 - 해당 파일 건너뜀]")
                log(f"이미지: {image_path}")
                log(f"JSON: {json_path}")
                log(f"오류: {e}")
                continue

        log(f"{class_folder} YOLO txt 생성 수: {class_label_count}")
        log(f"{class_folder} 객체 라벨 줄 수: {class_object_count}")

        total_labels += class_label_count
        total_objects += class_object_count

        # 이미지가 있는데 JSON이 없는 경우
        no_json_count = len(set(image_dict.keys()) - set(json_dict.keys()))
        skipped_no_json += no_json_count

    # split별 이미지 목록 txt 생성
    list_file = YOLO_DIR / f"{split_name}_images.txt"

    with open(list_file, "w", encoding="utf-8") as f:
        f.write("\n".join(split_image_list))

    log("")
    log("=" * 80)
    log(f"{split_name} 변환 결과")
    log(f"전체 이미지 수: {total_images}")
    log(f"전체 JSON 수: {total_jsons}")
    log(f"YOLO txt 생성 수: {total_labels}")
    log(f"이미지 목록 기록 수: {len(split_image_list)}")
    log(f"전체 객체 라벨 줄 수: {total_objects}")
    log(f"JSON 없는 이미지 수: {skipped_no_json}")
    log(f"잘못된 bbox/빈 라벨 제외 수: {skipped_invalid_bbox}")
    log(f"이미지 목록 파일: {list_file}")
    log("=" * 80)

    return {
        "split": split_name,
        "images": total_images,
        "jsons": total_jsons,
        "labels": total_labels,
        "image_list": len(split_image_list),
        "objects": total_objects,
        "invalid_bbox": skipped_invalid_bbox,
    }


# =========================================================
# 7. data.yaml 생성 함수
# =========================================================

def create_data_yaml():
    data_yaml_path = YOLO_DIR / "data.yaml"

    yaml_content = f"""path: {BASE_DIR.as_posix()}

train: {str((YOLO_DIR / "train_images.txt").as_posix())}
val: {str((YOLO_DIR / "val_images.txt").as_posix())}
test: {str((YOLO_DIR / "test_images.txt").as_posix())}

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
        f.write(yaml_content)

    log("")
    log(f"data.yaml 생성 완료: {data_yaml_path}")


# =========================================================
# 8. 최종 검증 함수
# =========================================================

def verify_yolo_dataset(results):
    log("")
    log("=" * 80)
    log("YOLO 데이터셋 최종 검증")
    log("=" * 80)

    expected = {
        "train": 98000,
        "val": 28000,
        "test": 14000,
    }

    all_ok = True

    for result in results:
        split_name = result["split"]
        expected_count = expected[split_name]

        ok = (
            result["labels"] == expected_count
            and result["image_list"] == expected_count
        )

        if not ok:
            all_ok = False

        log(
            f"{split_name} | "
            f"기대값: {expected_count} | "
            f"YOLO txt: {result['labels']} | "
            f"이미지 목록: {result['image_list']} | "
            f"{'정상' if ok else '확인 필요'}"
        )

    data_yaml_path = YOLO_DIR / "data.yaml"

    if data_yaml_path.exists():
        log(f"data.yaml 존재: 정상")
    else:
        log(f"data.yaml 존재: 확인 필요")
        all_ok = False

    if all_ok:
        log("YOLO 데이터셋 최종 검증 결과: 정상")
    else:
        log("YOLO 데이터셋 최종 검증 결과: 확인 필요")

    log("=" * 80)


# =========================================================
# 9. 전체 실행
# =========================================================

def main():
    log("YOLO 데이터셋 생성 시작")
    log(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"로그 파일: {LOG_FILE}")
    log("")

    results = []

    for split_name in SPLITS:
        result = process_split(split_name)
        results.append(result)

    create_data_yaml()
    verify_yolo_dataset(results)

    log("")
    log("YOLO 데이터셋 생성 전체 완료")
    log(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()