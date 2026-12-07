from pathlib import Path
import shutil
from collections import Counter

SRC_ROOT = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split"
)

DST_ROOT = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split_only4"
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_label_lines(label_path: Path):
    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = label_path.read_text(encoding="cp949").strip()

    if not text:
        return []

    return text.splitlines()


def find_image(images_dir: Path, stem: str):
    for p in images_dir.iterdir():
        if p.is_file() and p.stem == stem and p.suffix.lower() in IMAGE_EXTS:
            return p
    return None


def process_split(split: str):
    src_img_dir = SRC_ROOT / "images" / split
    src_lbl_dir = SRC_ROOT / "labels" / split

    dst_img_dir = DST_ROOT / "images" / split
    dst_lbl_dir = DST_ROOT / "labels" / split

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    kept_files = 0
    removed_files = 0

    original_counter = Counter()
    kept_counter = Counter()

    for txt_path in sorted(src_lbl_dir.glob("*.txt")):
        lines = read_label_lines(txt_path)

        only4_lines = []

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
            except ValueError:
                continue

            original_counter[class_id] += 1

            if class_id == 4:
                only4_lines.append(line.strip())
                kept_counter[class_id] += 1

        # 4번 crack 라벨이 하나도 없으면 이미지 자체를 제외
        if not only4_lines:
            removed_files += 1
            continue

        img_path = find_image(src_img_dir, txt_path.stem)
        if img_path is None:
            raise FileNotFoundError(f"이미지 없음: {txt_path.stem}")

        dst_img_path = dst_img_dir / img_path.name
        dst_lbl_path = dst_lbl_dir / txt_path.name

        shutil.copy2(img_path, dst_img_path)
        dst_lbl_path.write_text("\n".join(only4_lines), encoding="utf-8")

        kept_files += 1

    print("=" * 80)
    print(f"[{split}]")
    print(f"유지된 이미지/라벨 수: {kept_files}")
    print(f"제외된 파일 수: {removed_files}")
    print(f"원본 class id 분포: {dict(sorted(original_counter.items()))}")
    print(f"only4 class id 분포: {dict(sorted(kept_counter.items()))}")


def main():
    if DST_ROOT.exists():
        raise FileExistsError(
            f"이미 존재합니다. 안전을 위해 먼저 삭제하거나 이름을 바꾸세요:\n{DST_ROOT}"
        )

    for split in ["train", "val", "test"]:
        process_split(split)

    print("=" * 80)
    print("class4_crack_20000_split_only4 생성 완료")
    print(f"출력 폴더: {DST_ROOT}")


if __name__ == "__main__":
    main()