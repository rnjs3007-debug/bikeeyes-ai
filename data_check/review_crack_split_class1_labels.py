from pathlib import Path
import cv2
import csv
import shutil

# ============================================================
# 설정
# ============================================================

ROOT = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split"
)

OUTPUT_ROOT = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\review_crack_split_class1_output"
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "bollard",
    4: "crack",
}

# BGR 색상
CLASS_COLORS = {
    0: (255, 0, 0),      # blue
    1: (0, 0, 255),      # red - pothole 강조
    2: (255, 255, 0),    # cyan
    3: (0, 255, 255),    # yellow
    4: (0, 255, 0),      # green
}


# ============================================================
# 함수
# ============================================================

def read_yolo_label(label_path: Path):
    boxes = []

    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = label_path.read_text(encoding="cp949").strip()

    if not text:
        return boxes

    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()

        if len(parts) != 5:
            boxes.append({
                "line_no": line_no,
                "invalid": True,
                "raw": line,
            })
            continue

        try:
            cls = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            boxes.append({
                "line_no": line_no,
                "invalid": True,
                "raw": line,
            })
            continue

        boxes.append({
            "line_no": line_no,
            "invalid": False,
            "class_id": cls,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "raw": line,
        })

    return boxes


def find_image_by_stem(images_dir: Path, stem: str):
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    # 대소문자 확장자 대응
    for p in images_dir.iterdir():
        if p.is_file() and p.stem == stem and p.suffix.lower() in IMAGE_EXTS:
            return p

    return None


def draw_boxes(image, boxes):
    h_img, w_img = image.shape[:2]

    for box in boxes:
        if box.get("invalid"):
            continue

        cls = box["class_id"]

        x_center = box["x"] * w_img
        y_center = box["y"] * h_img
        bw = box["w"] * w_img
        bh = box["h"] * h_img

        x1 = int(x_center - bw / 2)
        y1 = int(y_center - bh / 2)
        x2 = int(x_center + bw / 2)
        y2 = int(y_center + bh / 2)

        x1 = max(0, min(x1, w_img - 1))
        y1 = max(0, min(y1, h_img - 1))
        x2 = max(0, min(x2, w_img - 1))
        y2 = max(0, min(y2, h_img - 1))

        color = CLASS_COLORS.get(cls, (255, 255, 255))
        label = f"{cls}:{CLASS_NAMES.get(cls, 'unknown')}"

        # 1번 pothole은 두껍게 강조
        thickness = 3 if cls == 1 else 2

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )

    return image


def process_split(split: str, summary_rows):
    images_dir = ROOT / "images" / split
    labels_dir = ROOT / "labels" / split

    output_img_dir = OUTPUT_ROOT / split / "drawn_images"
    output_label_dir = OUTPUT_ROOT / split / "labels"
    output_original_dir = OUTPUT_ROOT / split / "original_images"

    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)
    output_original_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(labels_dir.glob("*.txt"))

    target_file_count = 0
    target_box_count = 0

    for txt_path in txt_files:
        boxes = read_yolo_label(txt_path)

        class_ids = [
            b["class_id"] for b in boxes
            if not b.get("invalid")
        ]

        if 1 not in class_ids:
            continue

        stem = txt_path.stem
        img_path = find_image_by_stem(images_dir, stem)

        if img_path is None:
            print(f"[이미지 없음] {txt_path}")
            continue

        image = cv2.imread(str(img_path))

        if image is None:
            print(f"[이미지 읽기 실패] {img_path}")
            continue

        drawn = draw_boxes(image.copy(), boxes)

        pothole_count = class_ids.count(1)
        crack_count = class_ids.count(4)
        manhole_count = class_ids.count(0)
        bollard_count = class_ids.count(3)

        out_name = f"{split}_{stem}{img_path.suffix.lower()}"

        drawn_path = output_img_dir / out_name
        original_copy_path = output_original_dir / out_name
        label_copy_path = output_label_dir / f"{split}_{stem}.txt"

        cv2.imwrite(str(drawn_path), drawn)
        shutil.copy2(img_path, original_copy_path)
        shutil.copy2(txt_path, label_copy_path)

        target_file_count += 1
        target_box_count += pothole_count

        summary_rows.append({
            "split": split,
            "stem": stem,
            "image_path": str(img_path),
            "label_path": str(txt_path),
            "drawn_image_path": str(drawn_path),
            "class1_pothole_box_count": pothole_count,
            "class0_manhole_box_count": manhole_count,
            "class3_bollard_box_count": bollard_count,
            "class4_crack_box_count": crack_count,
            "all_class_ids": " ".join(map(str, class_ids)),
        })

    print("=" * 80)
    print(f"[{split}]")
    print(f"class 1 포함 이미지 수: {target_file_count}")
    print(f"class 1 bbox 수: {target_box_count}")


def main():
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for split in ["train", "val", "test"]:
        process_split(split, summary_rows)

    summary_csv = OUTPUT_ROOT / "_class1_review_summary.csv"

    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "split",
            "stem",
            "image_path",
            "label_path",
            "drawn_image_path",
            "class1_pothole_box_count",
            "class0_manhole_box_count",
            "class3_bollard_box_count",
            "class4_crack_box_count",
            "all_class_ids",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("=" * 80)
    print("검수 이미지 생성 완료")
    print(f"결과 폴더: {OUTPUT_ROOT}")
    print(f"요약 CSV: {summary_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()