from pathlib import Path
from PIL import Image, ImageDraw
import random
from datetime import datetime

# =========================================================
# 1. 기본 경로 설정
# =========================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

YOLO_DIR = BASE_DIR / "05_datasets" / "YOLO_640"

IMAGE_BASE_DIR = YOLO_DIR / "images"
LABEL_BASE_DIR = YOLO_DIR / "labels"

OUT_DIR = BASE_DIR / "07_results" / "bbox_check_class00"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"check_yolo_bbox_class00_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# 확인할 split
SPLITS = ["train", "val", "test"]

# split별 확인할 이미지 수
CHECK_COUNT_PER_SPLIT = 30

# 00번 클래스만 확인
TARGET_CLASS_ID = 0
TARGET_KEYWORD = "00_manhole"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


# =========================================================
# 2. 로그 함수
# =========================================================

def log(message):
    text = str(message)
    print(text, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# =========================================================
# 3. 이미지 파일 수집
# =========================================================

def get_image_files(image_dir):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{TARGET_KEYWORD}*{ext}"))

    return sorted(image_files)


# =========================================================
# 4. YOLO 좌표를 픽셀 bbox로 변환
# =========================================================

def yolo_line_to_pixel_bbox(yolo_line, image_width, image_height):
    """
    YOLO txt 형식:
    class_id x_center y_center width height

    모두 0~1 정규화 좌표이므로,
    640x640 이미지 기준 픽셀 좌표로 다시 변환한다.
    """

    parts = yolo_line.strip().split()

    if len(parts) != 5:
        return None

    try:
        class_id = int(float(parts[0]))
        x_center_norm = float(parts[1])
        y_center_norm = float(parts[2])
        width_norm = float(parts[3])
        height_norm = float(parts[4])
    except ValueError:
        return None

    # 정규화 좌표 범위 확인
    values = [x_center_norm, y_center_norm, width_norm, height_norm]

    for v in values:
        if v < 0 or v > 1:
            return None

    x_center = x_center_norm * image_width
    y_center = y_center_norm * image_height
    box_w = width_norm * image_width
    box_h = height_norm * image_height

    x1 = x_center - box_w / 2
    y1 = y_center - box_h / 2
    x2 = x_center + box_w / 2
    y2 = y_center + box_h / 2

    # 이미지 내부로 보정
    x1 = max(0, min(x1, image_width))
    y1 = max(0, min(y1, image_height))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))

    if x2 <= x1 or y2 <= y1:
        return None

    return {
        "class_id": class_id,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


# =========================================================
# 5. bbox 그리기
# =========================================================

def draw_bbox_on_image(image_path, label_path, out_path):
    image = Image.open(image_path).convert("RGB")
    image_width, image_height = image.size

    draw = ImageDraw.Draw(image)

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    valid_box_count = 0
    invalid_line_count = 0
    class_mismatch_count = 0

    for line in lines:
        bbox = yolo_line_to_pixel_bbox(
            yolo_line=line,
            image_width=image_width,
            image_height=image_height
        )

        if bbox is None:
            invalid_line_count += 1
            continue

        class_id = bbox["class_id"]

        if class_id != TARGET_CLASS_ID:
            class_mismatch_count += 1

        x1 = bbox["x1"]
        y1 = bbox["y1"]
        x2 = bbox["x2"]
        y2 = bbox["y2"]

        # bbox 박스 그리기
        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline="red",
            width=4
        )

        # 클래스 표시
        text = f"class {class_id}"
        text_x = x1
        text_y = max(0, y1 - 20)

        draw.text(
            (text_x, text_y),
            text,
            fill="red"
        )

        valid_box_count += 1

    image.save(out_path)

    return {
        "valid_box_count": valid_box_count,
        "invalid_line_count": invalid_line_count,
        "class_mismatch_count": class_mismatch_count,
        "image_width": image_width,
        "image_height": image_height,
    }


# =========================================================
# 6. split별 처리
# =========================================================

def check_split(split_name):
    log("=" * 80)
    log(f"[{split_name}] 00_manhole bbox 시각화 시작")
    log("=" * 80)

    image_dir = IMAGE_BASE_DIR / split_name
    label_dir = LABEL_BASE_DIR / split_name

    out_split_dir = OUT_DIR / split_name
    out_split_dir.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(image_dir)

    log(f"이미지 폴더: {image_dir}")
    log(f"라벨 폴더: {label_dir}")
    log(f"00_manhole 이미지 수: {len(image_files)}")

    if len(image_files) == 0:
        log("확인할 이미지가 없습니다.")
        return {
            "split": split_name,
            "checked": 0,
            "missing_label": 0,
            "invalid_label": 0,
            "class_mismatch": 0,
        }

    sample_count = min(CHECK_COUNT_PER_SPLIT, len(image_files))
    sample_files = random.sample(image_files, sample_count)

    checked = 0
    missing_label = 0
    invalid_label = 0
    class_mismatch = 0
    wrong_size = 0

    for image_path in sample_files:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            log(f"라벨 없음: {image_path.name}")
            missing_label += 1
            continue

        out_path = out_split_dir / f"bbox_check_{image_path.name}"

        result = draw_bbox_on_image(
            image_path=image_path,
            label_path=label_path,
            out_path=out_path
        )

        if result["image_width"] != 640 or result["image_height"] != 640:
            wrong_size += 1
            log(f"이미지 크기 확인 필요: {image_path.name} / {result['image_width']}x{result['image_height']}")

        if result["valid_box_count"] == 0:
            invalid_label += 1
            log(f"유효 bbox 없음: {image_path.name}")

        if result["class_mismatch_count"] > 0:
            class_mismatch += result["class_mismatch_count"]
            log(f"class_id 불일치: {image_path.name}")

        checked += 1
        log(f"저장 완료: {out_path}")

    log("")
    log(f"[{split_name}] 결과")
    log(f"시각화 생성 수: {checked}")
    log(f"라벨 없는 이미지 수: {missing_label}")
    log(f"유효 bbox 없는 라벨 수: {invalid_label}")
    log(f"class_id 불일치 수: {class_mismatch}")
    log(f"640x640 아닌 이미지 수: {wrong_size}")

    return {
        "split": split_name,
        "checked": checked,
        "missing_label": missing_label,
        "invalid_label": invalid_label,
        "class_mismatch": class_mismatch,
        "wrong_size": wrong_size,
    }


# =========================================================
# 7. 전체 실행
# =========================================================

def main():
    log("=" * 80)
    log("00_manhole YOLO bbox 시각화 검수 시작")
    log("=" * 80)
    log(f"로그 파일: {LOG_FILE}")
    log(f"결과 저장 폴더: {OUT_DIR}")
    log(f"split별 확인 수: {CHECK_COUNT_PER_SPLIT}")
    log("")

    results = []

    for split_name in SPLITS:
        result = check_split(split_name)
        results.append(result)

    log("")
    log("=" * 80)
    log("최종 요약")
    log("=" * 80)

    total_checked = 0
    total_missing_label = 0
    total_invalid_label = 0
    total_class_mismatch = 0
    total_wrong_size = 0

    for result in results:
        total_checked += result["checked"]
        total_missing_label += result["missing_label"]
        total_invalid_label += result["invalid_label"]
        total_class_mismatch += result["class_mismatch"]
        total_wrong_size += result["wrong_size"]

        log(
            f"{result['split']} | "
            f"시각화: {result['checked']} | "
            f"라벨 없음: {result['missing_label']} | "
            f"bbox 없음: {result['invalid_label']} | "
            f"class 불일치: {result['class_mismatch']} | "
            f"크기 오류: {result['wrong_size']}"
        )

    log("")
    log(f"전체 시각화 생성 수: {total_checked}")
    log(f"전체 라벨 없는 이미지 수: {total_missing_label}")
    log(f"전체 유효 bbox 없는 라벨 수: {total_invalid_label}")
    log(f"전체 class_id 불일치 수: {total_class_mismatch}")
    log(f"전체 640x640 아닌 이미지 수: {total_wrong_size}")

    if (
        total_checked > 0
        and total_missing_label == 0
        and total_invalid_label == 0
        and total_class_mismatch == 0
        and total_wrong_size == 0
    ):
        log("검수 결과: 정상")
    else:
        log("검수 결과: 확인 필요")

    log("=" * 80)
    log("00_manhole YOLO bbox 시각화 검수 완료")


if __name__ == "__main__":
    main()