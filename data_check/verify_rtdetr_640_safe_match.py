from pathlib import Path

# ============================================================
# RTDETR_640_SAFE 이미지-라벨 1:1 매칭 검증 코드
# ============================================================

DATASET_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\RTDETR_640_SAFE")

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def get_image_files(image_dir: Path):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return sorted(image_files)


def get_label_files(label_dir: Path):
    return sorted(label_dir.glob("*.txt"))


def main():
    print("=" * 80)
    print("RTDETR_640_SAFE 이미지-라벨 매칭 검증 시작")
    print("=" * 80)

    total_image_count = 0
    total_label_count = 0
    total_matched_count = 0
    total_only_image_count = 0
    total_only_label_count = 0

    for split in SPLITS:
        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split

        print()
        print("-" * 80)
        print(f"[{split}] 검증")
        print("-" * 80)

        if not image_dir.exists():
            print(f"[오류] 이미지 폴더 없음: {image_dir}")
            continue

        if not label_dir.exists():
            print(f"[오류] 라벨 폴더 없음: {label_dir}")
            continue

        image_files = get_image_files(image_dir)
        label_files = get_label_files(label_dir)

        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_files}

        matched = image_stems & label_stems
        only_images = sorted(image_stems - label_stems)
        only_labels = sorted(label_stems - image_stems)

        print(f"이미지 폴더: {image_dir}")
        print(f"라벨 폴더: {label_dir}")
        print(f"이미지 수: {len(image_files)}")
        print(f"라벨 수: {len(label_files)}")
        print(f"매칭 수: {len(matched)}")
        print(f"이미지만 있고 라벨 없는 수: {len(only_images)}")
        print(f"라벨만 있고 이미지 없는 수: {len(only_labels)}")

        if only_images:
            print()
            print("[이미지만 있고 라벨 없는 예시]")
            for name in only_images[:20]:
                print(f"  {name}")

        if only_labels:
            print()
            print("[라벨만 있고 이미지 없는 예시]")
            for name in only_labels[:20]:
                print(f"  {name}")

        total_image_count += len(image_files)
        total_label_count += len(label_files)
        total_matched_count += len(matched)
        total_only_image_count += len(only_images)
        total_only_label_count += len(only_labels)

    print()
    print("=" * 80)
    print("전체 검증 결과")
    print("=" * 80)
    print(f"전체 이미지 수: {total_image_count}")
    print(f"전체 라벨 수: {total_label_count}")
    print(f"전체 매칭 수: {total_matched_count}")
    print(f"이미지만 있고 라벨 없는 전체 수: {total_only_image_count}")
    print(f"라벨만 있고 이미지 없는 전체 수: {total_only_label_count}")

    print()
    if total_only_image_count == 0 and total_only_label_count == 0:
        print("최종 결과: 정상")
        print("RTDETR_640_SAFE 이미지와 txt 라벨이 모두 1:1로 매칭됩니다.")
    else:
        print("최종 결과: 확인 필요")
        print("이미지와 라벨이 맞지 않는 항목이 있습니다.")

    print("=" * 80)


if __name__ == "__main__":
    main()