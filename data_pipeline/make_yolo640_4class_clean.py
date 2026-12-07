from pathlib import Path
import shutil
import yaml

# ============================================================
# 1. 경로 설정
# ============================================================

SOURCE_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640")
OUTPUT_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_4class_clean")

SPLITS = ["train", "val", "test"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# 처음에는 False로 실행해서 결과만 확인
# 문제 없으면 True로 변경 후 다시 실행
DO_COPY = True


# ============================================================
# 2. 클래스 재매핑 설정
# ============================================================
# 기존 YOLO_640 기준:
# 0: manhole
# 1: pothole
# 2: flood_area
# 3: box              -> 제외
# 4: water_container  -> 새 id 3
# 5: kickboard        -> 제외
# 6: trash_pile       -> 제외

KEEP_CLASS_MAP = {
    0: 0,  # manhole
    1: 1,  # pothole
    2: 2,  # flood_area
    4: 3,  # water_container
}

NEW_CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "water_container",
}


def make_dirs():
    for split in SPLITS:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def find_image_by_stem(images_dir: Path, stem: str):
    for ext in IMAGE_EXTS:
        img_path = images_dir / f"{stem}{ext}"
        if img_path.exists():
            return img_path

        img_path_upper = images_dir / f"{stem}{ext.upper()}"
        if img_path_upper.exists():
            return img_path_upper

    return None


def filter_and_remap_label(label_path: Path):
    """
    기존 YOLO txt 라벨에서 남길 클래스만 필터링하고,
    class id를 새 번호로 변경한다.

    반환:
    - new_lines: 새 라벨 내용
    - used_new_class_ids: 이 이미지에 포함된 새 클래스 id 목록
    """
    new_lines = []
    used_new_class_ids = []

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        with open(label_path, "r", encoding="cp949") as f:
            lines = f.readlines()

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

        # 제외 클래스면 버림
        if old_class_id not in KEEP_CLASS_MAP:
            continue

        new_class_id = KEEP_CLASS_MAP[old_class_id]
        parts[0] = str(new_class_id)

        new_lines.append(" ".join(parts))
        used_new_class_ids.append(new_class_id)

    return new_lines, used_new_class_ids


def choose_file_prefix(used_new_class_ids):
    """
    이미지 안에 남긴 클래스가 여러 개 있을 수 있으므로,
    가장 앞에 나온 클래스 id 기준으로 파일명 prefix 결정
    """
    if not used_new_class_ids:
        return "unknown"

    main_class_id = used_new_class_ids[0]
    return NEW_CLASS_NAMES[main_class_id]


def process_split(split: str):
    images_dir = SOURCE_DIR / "images" / split
    labels_dir = SOURCE_DIR / "labels" / split

    out_images_dir = OUTPUT_DIR / "images" / split
    out_labels_dir = OUTPUT_DIR / "labels" / split

    if not images_dir.exists():
        print(f"[경로 없음] {images_dir}")
        return

    if not labels_dir.exists():
        print(f"[경로 없음] {labels_dir}")
        return

    label_files = sorted(labels_dir.glob("*.txt"))

    print(f"\n==============================")
    print(f"{split} 처리 시작")
    print(f"==============================")
    print(f"이미지 폴더: {images_dir}")
    print(f"라벨 폴더: {labels_dir}")
    print(f"라벨 파일 수: {len(label_files)}")

    copied_count = 0
    skipped_empty_count = 0
    missing_image_count = 0
    class_counts = {
        0: 0,
        1: 0,
        2: 0,
        3: 0,
    }

    for label_path in label_files:
        stem = label_path.stem

        image_path = find_image_by_stem(images_dir, stem)

        if image_path is None:
            missing_image_count += 1
            print(f"[이미지 없음] {label_path.name}")
            continue

        new_lines, used_new_class_ids = filter_and_remap_label(label_path)

        # 남길 클래스가 하나도 없으면 복사하지 않음
        if not new_lines:
            skipped_empty_count += 1
            continue

        for cid in used_new_class_ids:
            class_counts[cid] += 1

        prefix = choose_file_prefix(used_new_class_ids)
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

    print(f"\n[{split} 결과]")
    print(f"복사 대상 수: {copied_count}")
    print(f"제외 클래스만 있어서 스킵한 수: {skipped_empty_count}")
    print(f"라벨은 있는데 이미지 없는 수: {missing_image_count}")
    print("클래스별 객체 수:")
    for cid, count in class_counts.items():
        print(f"  {cid}: {NEW_CLASS_NAMES[cid]} = {count}")


def write_data_yaml():
    data = {
        "path": str(OUTPUT_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 4,
        "names": NEW_CLASS_NAMES,
    }

    yaml_path = OUTPUT_DIR / "data.yaml"

    if DO_COPY:
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False)

    print("\n[data.yaml 내용]")
    print(yaml.dump(data, allow_unicode=True, sort_keys=False))


def get_image_files(images_dir: Path):
    image_files = []

    if not images_dir.exists():
        return image_files

    for ext in IMAGE_EXTS:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))

    return sorted(image_files)


def check_final_dataset():
    print("\n==============================")
    print("최종 이미지/라벨 매칭 점검")
    print("==============================")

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
    print("YOLO_640 4클래스 clean dataset 생성")
    print("===================================")
    print(f"원본 경로: {SOURCE_DIR}")
    print(f"출력 경로: {OUTPUT_DIR}")
    print(f"DO_COPY: {DO_COPY}")

    make_dirs()

    for split in SPLITS:
        process_split(split)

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