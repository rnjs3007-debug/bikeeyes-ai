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

OUT_DIR = BASE_DIR / "07_results" / "bbox_check_random30"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"check_random30_yolo_bbox_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

SPLITS = ["train", "val", "test"]

CHECK_COUNT = 30

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "box",
    4: "water_container",
    5: "kickboard",
    6: "trash_pile",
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
# 3. 전체 이미지 파일 수집
# =========================================================

def get_all_image_files():
    all_images = []

    for split_name in SPLITS:
        image_dir = IMAGE_BASE_DIR / split_name

        for ext in IMAGE_EXTENSIONS:
            for image_path in image_dir.glob(f"*{ext}"):
                all_images.append((split_name, image_path))

    return sorted(all_images, key=lambda x: str(x[1]))


# =========================================================
# 4. YOLO 좌표를 픽셀 좌표로 변환
# =========================================================

def yolo_line_to_pixel_bbox(yolo_line, image_width, image_height):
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
    class_ids = []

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
        class_name = CLASS_NAMES.get(class_id, "unknown")

        x1 = bbox["x1"]
        y1 = bbox["y1"]
        x2 = bbox["x2"]
        y2 = bbox["y2"]

        # bbox 박스
        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline="red",
            width=4
        )

        # 클래스 텍스트
        text = f"{class_id}: {class_name}"
        text_x = x1
        text_y = max(0, y1 - 22)

        draw.text(
            (text_x, text_y),
            text,
            fill="red"
        )

        valid_box_count += 1
        class_ids.append(class_id)

    image.save(out_path)

    return {
        "image_width": image_width,
        "image_height": image_height,
        "valid_box_count": valid_box_count,
        "invalid_line_count": invalid_line_count,
        "class_ids": class_ids,
    }


# =========================================================
# 6. 전체 실행
# =========================================================

def main():
    log("=" * 80)
    log("YOLO_640 랜덤 30장 bbox 시각화 검수 시작")
    log("=" * 80)
    log(f"YOLO 폴더: {YOLO_DIR}")
    log(f"결과 저장 폴더: {OUT_DIR}")
    log(f"로그 파일: {LOG_FILE}")
    log("")

    all_images = get_all_image_files()

    log(f"전체 이미지 수: {len(all_images)}")

    if len(all_images) == 0:
        log("확인할 이미지가 없습니다.")
        return

    sample_count = min(CHECK_COUNT, len(all_images))
    sampled_images = random.sample(all_images, sample_count)

    checked = 0
    missing_label = 0
    invalid_label = 0
    wrong_size = 0

    class_count = {class_id: 0 for class_id in CLASS_NAMES.keys()}

    for idx, (split_name, image_path) in enumerate(sampled_images, start=1):
        label_path = LABEL_BASE_DIR / split_name / f"{image_path.stem}.txt"

        if not label_path.exists():
            log(f"[라벨 없음] split={split_name} | image={image_path.name}")
            missing_label += 1
            continue

        out_name = f"{idx:02d}_{split_name}_{image_path.name}"
        out_path = OUT_DIR / out_name

        result = draw_bbox_on_image(
            image_path=image_path,
            label_path=label_path,
            out_path=out_path
        )

        if result["image_width"] != 640 or result["image_height"] != 640:
            wrong_size += 1
            log(f"[크기 확인 필요] {image_path.name} | {result['image_width']}x{result['image_height']}")

        if result["valid_box_count"] == 0:
            invalid_label += 1
            log(f"[유효 bbox 없음] {image_path.name}")

        for class_id in result["class_ids"]:
            if class_id in class_count:
                class_count[class_id] += 1

        checked += 1

        log(
            f"[{idx:02d}/{sample_count}] 저장 완료 | "
            f"split={split_name} | "
            f"file={out_path.name} | "
            f"bbox={result['valid_box_count']} | "
            f"class={result['class_ids']}"
        )

    log("")
    log("=" * 80)
    log("최종 요약")
    log("=" * 80)
    log(f"랜덤 선택 수: {sample_count}")
    log(f"시각화 생성 수: {checked}")
    log(f"라벨 없는 이미지 수: {missing_label}")
    log(f"유효 bbox 없는 라벨 수: {invalid_label}")
    log(f"640x640 아닌 이미지 수: {wrong_size}")
    log("")

    log("클래스별 랜덤 샘플 포함 수")
    for class_id, count in class_count.items():
        log(f"{class_id}: {CLASS_NAMES[class_id]} | {count}장")

    if checked > 0 and missing_label == 0 and invalid_label == 0 and wrong_size == 0:
        log("")
        log("검수 결과: 정상")
    else:
        log("")
        log("검수 결과: 확인 필요")

    log("=" * 80)
    log("YOLO_640 랜덤 30장 bbox 시각화 검수 완료")


if __name__ == "__main__":
    main()