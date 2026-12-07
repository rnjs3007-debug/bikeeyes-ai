from pathlib import Path
import shutil
import yaml
import random

# ============================================================
# 1. 경로 설정
# ============================================================

# 기존 7클래스 YOLO 데이터셋
BASE_SOURCE_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640")

# 추가 클래스 2개
BOLLARD_DIR = Path(r"D:\Hanium_Bike_AI\04_split\crack,bollard\bbox_bollard_from_semantic")
CRACK_DIR = Path(r"D:\Hanium_Bike_AI\04_split\crack,bollard\crack_20000")

# 최종 출력 폴더
OUTPUT_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final")

SPLITS = ["train", "val", "test"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# 처음에는 False로 실행해서 로그만 확인
# 문제 없으면 True로 변경 후 다시 실행
DO_COPY = True

# 추가 클래스가 train/val/test로 안 나뉘어 있고 images/labels만 있을 때 사용할 분할 비율
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1
RANDOM_SEED = 42


# ============================================================
# 2. 최종 클래스 정의
# ============================================================
# 기존 YOLO_640 기준:
# 0: manhole          -> 유지, 새 id 0
# 1: pothole          -> 유지, 새 id 1
# 2: flood_area       -> 유지, 새 id 2
# 3: box              -> 제외
# 4: water_container  -> 제외
# 5: kickboard        -> 제외
# 6: trash_pile       -> 제외

BASE_KEEP_CLASS_MAP = {
    0: 0,  # manhole
    1: 1,  # pothole
    2: 2,  # flood_area
}

FINAL_CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "bollard",
    4: "crack",
}


def make_dirs():
    for split in SPLITS:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def get_image_files(images_dir: Path):
    """
    Windows에서는 대소문자 glob이 중복될 수 있어 set으로 중복 제거
    """
    image_files = set()

    if not images_dir.exists():
        return []

    for ext in IMAGE_EXTS:
        image_files.update(images_dir.glob(f"*{ext}"))
        image_files.update(images_dir.glob(f"*{ext.upper()}"))

    return sorted(image_files)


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


def filter_base_label(label_path: Path):
    """
    기존 7클래스 YOLO 라벨에서
    manhole, pothole, flood_area만 남기고
    class id를 0,1,2로 유지한다.
    """
    new_lines = []
    used_class_ids = []

    lines = read_label_lines(label_path)

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 5:
            print(f"[라벨 형식 오류] {label_path}")
            print(f"  내용: {line}")
            continue

        try:
            old_class_id = int(float(parts[0]))
        except ValueError:
            print(f"[class id 오류] {label_path}")
            print(f"  내용: {line}")
            continue

        # 제외 클래스는 버림
        if old_class_id not in BASE_KEEP_CLASS_MAP:
            continue

        new_class_id = BASE_KEEP_CLASS_MAP[old_class_id]
        parts[0] = str(new_class_id)

        new_lines.append(" ".join(parts))
        used_class_ids.append(new_class_id)

    return new_lines, used_class_ids


def rewrite_single_class_label(label_path: Path, new_class_id: int):
    """
    추가 클래스용.
    기존 txt 안의 class id가 무엇이든 전부 new_class_id로 변경한다.
    """
    new_lines = []

    lines = read_label_lines(label_path)

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 5:
            print(f"[라벨 형식 오류] {label_path}")
            print(f"  내용: {line}")
            continue

        parts[0] = str(new_class_id)
        new_lines.append(" ".join(parts))

    return new_lines


def get_prefix_from_class_ids(class_ids):
    if not class_ids:
        return "unknown"

    main_class_id = class_ids[0]
    return FINAL_CLASS_NAMES[main_class_id]


def copy_base_yolo640():
    """
    기존 YOLO_640에서 manhole, pothole, flood_area만 추출
    """
    print("\n===================================")
    print("1단계: 기존 YOLO_640에서 3개 클래스 추출")
    print("===================================")

    for split in SPLITS:
        images_dir = BASE_SOURCE_DIR / "images" / split
        labels_dir = BASE_SOURCE_DIR / "labels" / split

        out_images_dir = OUTPUT_DIR / "images" / split
        out_labels_dir = OUTPUT_DIR / "labels" / split

        if not images_dir.exists():
            print(f"[경로 없음] {images_dir}")
            continue

        if not labels_dir.exists():
            print(f"[경로 없음] {labels_dir}")
            continue

        label_files = sorted(labels_dir.glob("*.txt"))

        copied_count = 0
        skipped_count = 0
        missing_image_count = 0

        object_counts = {
            0: 0,
            1: 0,
            2: 0,
        }

        print(f"\n[{split}]")
        print(f"라벨 파일 수: {len(label_files)}")

        for label_path in label_files:
            stem = label_path.stem
            image_path = find_image_by_stem(images_dir, stem)

            if image_path is None:
                missing_image_count += 1
                print(f"[이미지 없음] {label_path.name}")
                continue

            new_lines, used_class_ids = filter_base_label(label_path)

            # 남길 클래스가 없는 이미지는 제외
            if not new_lines:
                skipped_count += 1
                continue

            for cid in used_class_ids:
                object_counts[cid] += 1

            prefix = get_prefix_from_class_ids(used_class_ids)
            new_stem = f"{prefix}_{split}_{copied_count + 1:06d}"

            dst_image_path = out_images_dir / f"{new_stem}{image_path.suffix.lower()}"
            dst_label_path = out_labels_dir / f"{new_stem}.txt"

            print(f"[복사 예정] {image_path.name} -> {dst_image_path.name}")

            if DO_COPY:
                shutil.copy2(image_path, dst_image_path)

                with open(dst_label_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(new_lines))
                    f.write("\n")

            copied_count += 1

        print(f"[{split} 기존 3클래스 결과]")
        print(f"복사 대상 수: {copied_count}")
        print(f"제외 클래스만 있어서 스킵한 수: {skipped_count}")
        print(f"라벨은 있는데 이미지 없는 수: {missing_image_count}")
        print("객체 수:")
        for cid, count in object_counts.items():
            print(f"  {cid}: {FINAL_CLASS_NAMES[cid]} = {count}")


def detect_dataset_structure(dataset_dir: Path):
    """
    추가 데이터셋 구조 감지

    지원 구조 A:
    dataset/images/train
    dataset/labels/train

    지원 구조 B:
    dataset/train/images
    dataset/train/labels

    지원 구조 C:
    dataset/images
    dataset/labels
    """
    # split이 나뉜 구조인지 확인
    structure = {}

    for split in SPLITS:
        candidates = [
            (
                dataset_dir / "images" / split,
                dataset_dir / "labels" / split,
            ),
            (
                dataset_dir / split / "images",
                dataset_dir / split / "labels",
            ),
        ]

        for images_dir, labels_dir in candidates:
            if images_dir.exists() and labels_dir.exists():
                structure[split] = (images_dir, labels_dir)
                break

    if structure:
        return "split", structure

    # split 없이 images/labels만 있는 구조
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"

    if images_dir.exists() and labels_dir.exists():
        return "flat", {
            "all": (images_dir, labels_dir)
        }

    return "unknown", {}


def split_flat_label_files(label_files):
    """
    추가 데이터셋이 train/val/test로 나뉘어 있지 않을 때 7:2:1 분할
    """
    label_files = list(label_files)
    random.seed(RANDOM_SEED)
    random.shuffle(label_files)

    total = len(label_files)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    return {
        "train": label_files[:train_end],
        "val": label_files[train_end:val_end],
        "test": label_files[val_end:],
    }


def get_next_index(split: str):
    """
    같은 split 안에서 기존 파일 수 이후 번호부터 시작
    """
    out_images_dir = OUTPUT_DIR / "images" / split
    return len(get_image_files(out_images_dir)) + 1


def copy_extra_dataset(dataset_dir: Path, class_name: str, new_class_id: int):
    """
    bollard, crack 추가 클래스 복사
    """
    print("\n===================================")
    print(f"2단계: 추가 클래스 병합 - {class_name}")
    print("===================================")
    print(f"경로: {dataset_dir}")

    if not dataset_dir.exists():
        print(f"[경로 없음] {dataset_dir}")
        return

    structure_type, structure = detect_dataset_structure(dataset_dir)

    if structure_type == "unknown":
        print("[구조 인식 실패] images/labels 구조를 찾지 못했습니다.")
        return

    # 이미 train/val/test로 나뉜 구조
    if structure_type == "split":
        for split in SPLITS:
            if split not in structure:
                print(f"[스킵] {class_name} / {split} 구조 없음")
                continue

            images_dir, labels_dir = structure[split]
            label_files = sorted(labels_dir.glob("*.txt"))

            copy_extra_label_files(
                split=split,
                images_dir=images_dir,
                labels_dir=labels_dir,
                label_files=label_files,
                class_name=class_name,
                new_class_id=new_class_id,
            )

    # images/labels만 있는 구조
    elif structure_type == "flat":
        images_dir, labels_dir = structure["all"]
        label_files = sorted(labels_dir.glob("*.txt"))
        split_files = split_flat_label_files(label_files)

        for split in SPLITS:
            copy_extra_label_files(
                split=split,
                images_dir=images_dir,
                labels_dir=labels_dir,
                label_files=split_files[split],
                class_name=class_name,
                new_class_id=new_class_id,
            )


def copy_extra_label_files(split, images_dir, labels_dir, label_files, class_name, new_class_id):
    out_images_dir = OUTPUT_DIR / "images" / split
    out_labels_dir = OUTPUT_DIR / "labels" / split

    start_index = get_next_index(split)

    copied_count = 0
    missing_image_count = 0
    empty_label_count = 0
    object_count = 0

    print(f"\n[{split} / {class_name}]")
    print(f"이미지 폴더: {images_dir}")
    print(f"라벨 폴더: {labels_dir}")
    print(f"라벨 파일 수: {len(label_files)}")
    print(f"시작 번호: {start_index}")

    for i, label_path in enumerate(label_files, start=start_index):
        stem = label_path.stem
        image_path = find_image_by_stem(images_dir, stem)

        if image_path is None:
            missing_image_count += 1
            print(f"[이미지 없음] {label_path.name}")
            continue

        new_lines = rewrite_single_class_label(label_path, new_class_id)

        if not new_lines:
            empty_label_count += 1
            continue

        object_count += len(new_lines)

        new_stem = f"{class_name}_{split}_{i:06d}"

        dst_image_path = out_images_dir / f"{new_stem}{image_path.suffix.lower()}"
        dst_label_path = out_labels_dir / f"{new_stem}.txt"

        print(f"[복사 예정] {image_path.name} -> {dst_image_path.name}")

        if DO_COPY:
            shutil.copy2(image_path, dst_image_path)

            with open(dst_label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines))
                f.write("\n")

        copied_count += 1

    print(f"[{split} / {class_name} 결과]")
    print(f"복사 대상 수: {copied_count}")
    print(f"이미지 없는 라벨 수: {missing_image_count}")
    print(f"빈 라벨 수: {empty_label_count}")
    print(f"객체 수: {object_count}")


def write_data_yaml():
    data = {
        "path": str(OUTPUT_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 5,
        "names": FINAL_CLASS_NAMES,
    }

    yaml_path = OUTPUT_DIR / "data.yaml"

    if DO_COPY:
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False)

    print("\n[data.yaml 내용]")
    print(yaml.dump(data, allow_unicode=True, sort_keys=False))


def check_final_dataset():
    print("\n===================================")
    print("최종 이미지/라벨 매칭 점검")
    print("===================================")

    for split in SPLITS:
        images_dir = OUTPUT_DIR / "images" / split
        labels_dir = OUTPUT_DIR / "labels" / split

        image_files = get_image_files(images_dir)
        label_files = sorted(labels_dir.glob("*.txt")) if labels_dir.exists() else []

        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_files}

        missing_labels = image_stems - label_stems
        extra_labels = label_stems - image_stems

        print(f"\n[{split}]")
        print(f"images: {len(image_files)}")
        print(f"labels: {len(label_files)}")
        print(f"라벨 없는 이미지: {len(missing_labels)}")
        print(f"이미지 없는 라벨: {len(extra_labels)}")

        if missing_labels:
            print("라벨 없는 이미지 예시:", list(missing_labels)[:10])

        if extra_labels:
            print("이미지 없는 라벨 예시:", list(extra_labels)[:10])


def main():
    print("===================================")
    print("YOLOv8 5클래스 final dataset 생성")
    print("===================================")
    print(f"기존 YOLO 원본: {BASE_SOURCE_DIR}")
    print(f"bollard 원본: {BOLLARD_DIR}")
    print(f"crack 원본: {CRACK_DIR}")
    print(f"출력 경로: {OUTPUT_DIR}")
    print(f"DO_COPY: {DO_COPY}")

    make_dirs()

    copy_base_yolo640()

    copy_extra_dataset(
        dataset_dir=BOLLARD_DIR,
        class_name="bollard",
        new_class_id=3,
    )

    copy_extra_dataset(
        dataset_dir=CRACK_DIR,
        class_name="crack",
        new_class_id=4,
    )

    write_data_yaml()
    check_final_dataset()

    print("\n===================================")
    print("작업 종료")
    print("===================================")

    if not DO_COPY:
        print("\n현재는 DO_COPY = False 상태입니다.")
        print("로그를 확인한 뒤 문제가 없으면 DO_COPY = True로 바꾸고 다시 실행하세요.")


if __name__ == "__main__":
    main()