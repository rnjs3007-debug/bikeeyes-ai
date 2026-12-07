from pathlib import Path

BASE_DIR = Path(r"D:\Hanium_Bike_AI")
YOLO_DIR = BASE_DIR / "05_datasets" / "YOLO_640"

OUT_DIR = YOLO_DIR / "verified_lists"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

CLASS_NAMES = [
    "manhole",
    "pothole",
    "flood_area",
    "box",
    "water_container",
    "kickboard",
    "trash_pile",
]


def collect_images(image_dir: Path):
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))
    return sorted(image_files)


def main():
    print("=" * 80)
    print("YOLO_640 verified image list 생성")
    print("=" * 80)

    yaml_lines = []

    for split in SPLITS:
        image_dir = YOLO_DIR / "images" / split
        label_dir = YOLO_DIR / "labels" / split
        out_txt = OUT_DIR / f"{split}_verified.txt"

        image_files = collect_images(image_dir)

        verified_images = []
        images_without_label = []
        unreadable_path_count = 0

        for img_path in image_files:
            label_path = label_dir / f"{img_path.stem}.txt"

            if not img_path.exists():
                unreadable_path_count += 1
                continue

            if not label_path.exists():
                images_without_label.append(img_path)
                continue

            verified_images.append(img_path)

        with open(out_txt, "w", encoding="utf-8") as f:
            for img_path in verified_images:
                f.write(img_path.as_posix() + "\n")

        label_files = list(label_dir.glob("*.txt"))
        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_files}
        labels_without_image = sorted(label_stems - image_stems)

        print()
        print(f"[{split}]")
        print(f"이미지 폴더: {image_dir}")
        print(f"라벨 폴더: {label_dir}")
        print(f"전체 이미지 수: {len(image_files)}")
        print(f"전체 라벨 수: {len(label_files)}")
        print(f"verified 이미지 수: {len(verified_images)}")
        print(f"이미지는 있는데 라벨 없는 수: {len(images_without_label)}")
        print(f"라벨은 있는데 이미지 없는 수: {len(labels_without_image)}")
        print(f"존재 확인 실패 이미지 수: {unreadable_path_count}")
        print(f"목록 파일 생성: {out_txt}")

        if images_without_label:
            print("이미지는 있는데 라벨 없는 예시:")
            for p in images_without_label[:10]:
                print(f"  {p.name}")

        if labels_without_image:
            print("라벨은 있는데 이미지 없는 예시:")
            for name in labels_without_image[:10]:
                print(f"  {name}")

        yaml_lines.append(f"{split}: {out_txt.as_posix()}")

    verified_yaml = OUT_DIR / "data_verified.yaml"

    names_text = "\n".join([f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)])

    yaml_text = f"""{yaml_lines[0]}
{yaml_lines[1]}
{yaml_lines[2]}

nc: {len(CLASS_NAMES)}

names:
{names_text}
"""

    with open(verified_yaml, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    print()
    print("=" * 80)
    print("verified data.yaml 생성 완료")
    print(verified_yaml)
    print("=" * 80)


if __name__ == "__main__":
    main()