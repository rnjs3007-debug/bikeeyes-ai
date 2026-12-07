from pathlib import Path

BASE_DIR = Path(r"D:\Hanium_Bike_AI")
YOLO_DIR = BASE_DIR / "05_datasets" / "YOLO_640"

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def get_image_stems(image_dir):
    stems = set()
    files = []

    for ext in IMAGE_EXTENSIONS:
        found = list(image_dir.glob(f"*{ext}"))
        files.extend(found)
        stems.update(p.stem for p in found)

    return stems, files


def get_label_stems(label_dir):
    files = list(label_dir.glob("*.txt"))
    stems = {p.stem for p in files}
    return stems, files


def main():
    print("=" * 80)
    print("YOLO_640 이미지-라벨 매칭 검증")
    print("=" * 80)

    total_problem = 0

    for split in SPLITS:
        image_dir = YOLO_DIR / "images" / split
        label_dir = YOLO_DIR / "labels" / split

        image_stems, image_files = get_image_stems(image_dir)
        label_stems, label_files = get_label_stems(label_dir)

        only_images = sorted(image_stems - label_stems)
        only_labels = sorted(label_stems - image_stems)
        matched = image_stems & label_stems

        print()
        print(f"[{split}]")
        print(f"이미지 폴더: {image_dir}")
        print(f"라벨 폴더: {label_dir}")
        print(f"이미지 수: {len(image_files)}")
        print(f"라벨 수: {len(label_files)}")
        print(f"매칭 수: {len(matched)}")
        print(f"이미지만 있고 라벨 없는 수: {len(only_images)}")
        print(f"라벨만 있고 이미지 없는 수: {len(only_labels)}")

        if only_images:
            print()
            print("이미지만 있고 라벨 없는 예시:")
            for name in only_images[:20]:
                print(f"  {name}")

        if only_labels:
            print()
            print("라벨만 있고 이미지 없는 예시:")
            for name in only_labels[:20]:
                print(f"  {name}")

        total_problem += len(only_images) + len(only_labels)

    print()
    print("=" * 80)

    if total_problem == 0:
        print("최종 결과: 정상")
        print("이미지와 YOLO txt 라벨이 모두 1:1로 매칭됩니다.")
    else:
        print("최종 결과: 확인 필요")
        print(f"총 문제 파일 수: {total_problem}")

    print("=" * 80)


if __name__ == "__main__":
    main()