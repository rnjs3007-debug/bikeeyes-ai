import random
from pathlib import Path

from PIL import Image, ImageDraw


CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "box",
    4: "water_container",
    5: "kickboard",
    6: "trash_pile"
}


def read_yolo_label(label_path):
    """
    YOLO txt 라벨 파일을 읽습니다.

    YOLO 형식:
    class_id cx cy w h
    """
    label_path = Path(label_path)

    if not label_path.exists():
        raise FileNotFoundError(f"라벨 파일을 찾을 수 없습니다: {label_path}")

    boxes = []

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"YOLO 라벨 형식이 잘못되었습니다: {line}")

        class_id = int(parts[0])
        cx = float(parts[1])
        cy = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])

        boxes.append({
            "class_id": class_id,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h
        })

    return boxes


def yolo_to_pixel(box, image_width, image_height):
    """
    YOLO 정규화 좌표를 픽셀 좌표로 변환합니다.
    """
    cx = box["cx"] * image_width
    cy = box["cy"] * image_height
    w = box["w"] * image_width
    h = box["h"] * image_height

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def draw_bbox_on_image(image_path, label_path, output_path):
    """
    이미지 위에 bbox를 그려서 저장합니다.
    """
    image_path = Path(image_path)
    label_path = Path(label_path)
    output_path = Path(output_path)

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    image_width, image_height = image.size

    boxes = read_yolo_label(label_path)

    for box in boxes:
        class_id = box["class_id"]
        class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")

        x1, y1, x2, y2 = yolo_to_pixel(box, image_width, image_height)

        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline="red",
            width=3
        )

        text = f"{class_id}: {class_name}"
        text_x = x1
        text_y = max(0, y1 - 20)

        text_bbox = draw.textbbox((text_x, text_y), text)
        draw.rectangle(text_bbox, fill="red")
        draw.text((text_x, text_y), text, fill="white")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def create_preview_images(dataset_root, split="test", sample_count=30):
    """
    전처리 결과 폴더에서 bbox 미리보기 이미지를 생성합니다.

    입력:
    dataset_root/
    ├── images/split
    └── labels/split

    출력:
    dataset_root/preview_bbox/split
    """
    dataset_root = Path(dataset_root)

    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    output_dir = dataset_root / "preview_bbox" / split

    if not image_dir.exists():
        raise FileNotFoundError(f"이미지 폴더가 없습니다: {image_dir}")

    if not label_dir.exists():
        raise FileNotFoundError(f"라벨 폴더가 없습니다: {label_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = []
    image_files.extend(image_dir.glob("*.jpg"))
    image_files.extend(image_dir.glob("*.jpeg"))
    image_files.extend(image_dir.glob("*.png"))

    image_files = sorted(image_files)

    if not image_files:
        raise FileNotFoundError(f"이미지 파일이 없습니다: {image_dir}")

    sample_count = min(sample_count, len(image_files))
    sampled_images = random.sample(image_files, sample_count)

    success_count = 0
    error_count = 0
    errors = []

    for image_path in sampled_images:
        try:
            label_path = label_dir / f"{image_path.stem}.txt"
            output_path = output_dir / f"preview_{image_path.name}"

            draw_bbox_on_image(
                image_path=image_path,
                label_path=label_path,
                output_path=output_path
            )

            success_count += 1

        except Exception as e:
            error_count += 1
            errors.append(f"{image_path.name} | {str(e)}")

    return {
        "dataset_root": str(dataset_root),
        "split": split,
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "output_dir": str(output_dir),
        "success_count": success_count,
        "error_count": error_count,
        "errors": errors
    }


if __name__ == "__main__":
    BASE_DIR = Path("D:/Hanium_Bike_AI")
    DATASET_ROOT = BASE_DIR / "05_datasets" / "YOLO_GUI_640_TEST_30"

    result = create_preview_images(
        dataset_root=DATASET_ROOT,
        split="test",
        sample_count=30
    )

    print("========================================")
    print("bbox 미리보기 생성 완료")
    print("========================================")
    print(f"출력 폴더: {result['output_dir']}")
    print(f"성공 수: {result['success_count']}")
    print(f"오류 수: {result['error_count']}")

    if result["errors"]:
        print("[오류 목록]")
        for error in result["errors"]:
            print(error)