from pathlib import Path
import shutil

# ============================================================
# 1. 경로 설정
# ============================================================

SRC_IMAGES_DIR = Path(r"D:\Hanium_Bike_AI\04_split\crack,bollard\crack_20000\images\valid")
SRC_LABELS_DIR = Path(r"D:\Hanium_Bike_AI\04_split\crack,bollard\crack_20000\labels\valid")

DST_IMAGES_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final\images\val")
DST_LABELS_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final\labels\val")

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# 최종 data.yaml 기준 crack class id
CRACK_CLASS_ID = 4

# 처음에는 False로 실행해서 점검
# 문제 없으면 True로 변경
DO_COPY = True


def find_image_by_stem(images_dir: Path, stem: str):
    for ext in IMAGE_EXTS:
        candidates = [
            images_dir / f"{stem}{ext}",
            images_dir / f"{stem}{ext.upper()}",
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

    return None


def read_label_lines(label_path: Path):
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            return f.readlines()
    except UnicodeDecodeError:
        with open(label_path, "r", encoding="cp949") as f:
            return f.readlines()


def rewrite_crack_label(label_path: Path):
    """
    기존 crack 라벨의 class id가 무엇이든 전부 4로 변경
    """
    new_lines = []

    lines = read_label_lines(label_path)

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 5:
            print(f"[라벨 형식 오류] {label_path.name} / {line}")
            continue

        parts[0] = str(CRACK_CLASS_ID)
        new_lines.append(" ".join(parts))

    return new_lines


def main():
    print("===================================")
    print("crack valid -> final val 보충 시작")
    print("===================================")
    print(f"원본 images: {SRC_IMAGES_DIR}")
    print(f"원본 labels: {SRC_LABELS_DIR}")
    print(f"출력 images: {DST_IMAGES_DIR}")
    print(f"출력 labels: {DST_LABELS_DIR}")
    print(f"DO_COPY: {DO_COPY}")

    if not SRC_IMAGES_DIR.exists():
        print(f"[오류] 원본 images 폴더 없음: {SRC_IMAGES_DIR}")
        return

    if not SRC_LABELS_DIR.exists():
        print(f"[오류] 원본 labels 폴더 없음: {SRC_LABELS_DIR}")
        return

    DST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    DST_LABELS_DIR.mkdir(parents=True, exist_ok=True)

    label_files = sorted(SRC_LABELS_DIR.glob("*.txt"))

    print(f"\n원본 valid 라벨 수: {len(label_files)}")

    copied_count = 0
    missing_image_count = 0
    empty_label_count = 0

    for idx, label_path in enumerate(label_files, start=1):
        stem = label_path.stem
        image_path = find_image_by_stem(SRC_IMAGES_DIR, stem)

        if image_path is None:
            missing_image_count += 1
            print(f"[이미지 없음] {label_path.name}")
            continue

        new_lines = rewrite_crack_label(label_path)

        if not new_lines:
            empty_label_count += 1
            print(f"[빈 라벨] {label_path.name}")
            continue

        new_stem = f"crack_val_{idx:06d}"

        dst_image_path = DST_IMAGES_DIR / f"{new_stem}{image_path.suffix.lower()}"
        dst_label_path = DST_LABELS_DIR / f"{new_stem}.txt"

        print(f"[복사 예정] {image_path.name} -> {dst_image_path.name}")

        if DO_COPY:
            shutil.copy2(image_path, dst_image_path)

            with open(dst_label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines))
                f.write("\n")

        copied_count += 1

    print("\n===================================")
    print("작업 결과")
    print("===================================")
    print(f"복사 대상 수: {copied_count}")
    print(f"이미지 없는 라벨 수: {missing_image_count}")
    print(f"빈 라벨 수: {empty_label_count}")

    if not DO_COPY:
        print("\n현재는 DO_COPY = False 상태입니다.")
        print("문제가 없으면 DO_COPY = True로 바꾸고 다시 실행하세요.")


if __name__ == "__main__":
    main()