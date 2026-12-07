from pathlib import Path
from PIL import Image
import shutil
import csv

DATASET_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final")
BAD_DIR = DATASET_DIR / "_bad_files"
SPLITS = ["train", "val", "test"]
EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

MOVE_BAD_FILES = True

def collect_images(image_dir):
    files = []
    for ext in EXTS:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(files)

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            img.convert("RGB")

        return True, ""
    except Exception as e:
        return False, str(e)

def main():
    report_path = BAD_DIR / "bad_images_report.csv"
    BAD_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    bad_count = 0

    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_path", "label_path", "error"])

        for split in SPLITS:
            image_dir = DATASET_DIR / "images" / split
            label_dir = DATASET_DIR / "labels" / split

            images = collect_images(image_dir)

            print("=" * 80)
            print(f"[{split}] 검사 시작: {len(images)}장")
            print("=" * 80)

            for i, img_path in enumerate(images, start=1):
                total += 1

                ok, err = is_valid_image(img_path)

                if not ok:
                    bad_count += 1
                    label_path = label_dir / f"{img_path.stem}.txt"

                    print(f"[손상] {img_path}")
                    print(f"       {err}")

                    writer.writerow([
                        split,
                        str(img_path),
                        str(label_path),
                        err,
                    ])

                    if MOVE_BAD_FILES:
                        bad_img_dir = BAD_DIR / "images" / split
                        bad_lbl_dir = BAD_DIR / "labels" / split
                        bad_img_dir.mkdir(parents=True, exist_ok=True)
                        bad_lbl_dir.mkdir(parents=True, exist_ok=True)

                        shutil.move(str(img_path), str(bad_img_dir / img_path.name))

                        if label_path.exists():
                            shutil.move(str(label_path), str(bad_lbl_dir / label_path.name))

                if i % 5000 == 0:
                    print(f"[{split}] {i}/{len(images)} 검사 완료")

            print(f"[{split}] 검사 완료")

    print()
    print("=" * 80)
    print("전체 검사 완료")
    print(f"전체 검사 이미지 수: {total}")
    print(f"손상 이미지 수: {bad_count}")
    print(f"리포트: {report_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()