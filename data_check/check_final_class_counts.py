from pathlib import Path
from collections import Counter

ROOT = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final")

SPLITS = ["train", "val", "test"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

CLASS_PREFIXES = [
    "manhole",
    "pothole",
    "flood_area",
    "bollard",
    "crack",
]

def get_images(folder: Path):
    files = set()
    for ext in IMAGE_EXTS:
        files.update(folder.glob(f"*{ext}"))
        files.update(folder.glob(f"*{ext.upper()}"))
    return sorted(files)

for split in SPLITS:
    images_dir = ROOT / "images" / split
    labels_dir = ROOT / "labels" / split

    image_files = get_images(images_dir)
    label_files = sorted(labels_dir.glob("*.txt"))

    print("\n==============================")
    print(f"[{split}]")
    print("==============================")
    print(f"images: {len(image_files)}")
    print(f"labels: {len(label_files)}")

    image_counter = Counter()
    label_counter = Counter()

    for p in image_files:
        for prefix in CLASS_PREFIXES:
            if p.name.startswith(prefix + "_"):
                image_counter[prefix] += 1
                break

    for p in label_files:
        for prefix in CLASS_PREFIXES:
            if p.name.startswith(prefix + "_"):
                label_counter[prefix] += 1
                break

    print("\n이미지 클래스별 개수:")
    for prefix in CLASS_PREFIXES:
        print(f"  {prefix}: {image_counter[prefix]}")

    print("\n라벨 클래스별 개수:")
    for prefix in CLASS_PREFIXES:
        print(f"  {prefix}: {label_counter[prefix]}")