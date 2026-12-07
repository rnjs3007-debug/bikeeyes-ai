from pathlib import Path
import shutil
import random
import csv
from collections import Counter

# ============================================================
# 경로 설정
# ============================================================

USE_DIR = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use"
)

OUTPUT_ROOT = USE_DIR / "finetune_5class_20000_each_testbed_refactored"

OUTPUT_IMAGES_ROOT = OUTPUT_ROOT / "images"
OUTPUT_LABELS_ROOT = OUTPUT_ROOT / "labels"

CRACK_SPLIT_ROOT = USE_DIR / "class4_crack_20000_split"

NEGATIVE_FOLDERS = [
    USE_DIR / "negative1",
    USE_DIR / "negative2",
]

RESUME_REPORT_CSV = OUTPUT_ROOT / "resume_report_class4_negative.csv"
FINAL_CHECK_CSV = OUTPUT_ROOT / "final_check_report.csv"
DATA_YAML = OUTPUT_ROOT / "data.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

RANDOM_SEED = 42

CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "bollard",
    4: "crack",
}


# ============================================================
# 기본 파일 함수
# ============================================================

def get_image_files(images_dir: Path):
    if not images_dir.exists():
        return []

    return sorted([
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])


def get_label_files(labels_dir: Path):
    if not labels_dir.exists():
        return []

    return sorted([
        p for p in labels_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    ])


def ensure_output_dirs_exist():
    if not OUTPUT_ROOT.exists():
        raise FileNotFoundError(f"출력 폴더가 없습니다: {OUTPUT_ROOT}")

    for split in ["train", "val", "test"]:
        (OUTPUT_IMAGES_ROOT / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_LABELS_ROOT / split).mkdir(parents=True, exist_ok=True)


# ============================================================
# class4 / negative 기존 partial 결과만 삭제
# ============================================================

def cleanup_class4_and_negative_outputs():
    """
    class 4 crack과 negative 출력 파일만 삭제한다.
    class 0,1,2,3 결과는 건드리지 않는다.

    삭제 대상 prefix:
    - c4_crack_
    - negative_
    """

    target_prefixes = (
        "c4_crack_",
        "negative_",
    )

    deleted_count = 0

    print("=" * 100)
    print("[준비] class 4 crack / negative partial output 정리")
    print("=" * 100)

    for split in ["train", "val", "test"]:
        for folder in [OUTPUT_IMAGES_ROOT / split, OUTPUT_LABELS_ROOT / split]:
            if not folder.exists():
                continue

            for file_path in folder.iterdir():
                if not file_path.is_file():
                    continue

                if file_path.stem.startswith(target_prefixes):
                    file_path.unlink()
                    deleted_count += 1

    print(f"삭제된 class4/negative partial 파일 수: {deleted_count}")
    print("class 0, 1, 2, 3 파일은 유지했습니다.")


# ============================================================
# YOLO 라벨 읽기
# ============================================================

def read_yolo_label(label_path: Path):
    boxes = []
    invalid_lines = []

    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = label_path.read_text(encoding="cp949").strip()

    if text == "":
        return boxes, invalid_lines

    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()

        if len(parts) != 5:
            invalid_lines.append((line_no, line))
            continue

        try:
            cls = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            invalid_lines.append((line_no, line))
            continue

        boxes.append({
            "class_id": cls,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
        })

    return boxes, invalid_lines


def validate_label_classes(pairs, allowed_classes={0, 1, 2, 3, 4}, allow_empty=False, name=""):
    invalid_files = []

    for pair in pairs:
        boxes, invalid_lines = read_yolo_label(pair["label_path"])

        if invalid_lines:
            invalid_files.append((pair["label_path"], "invalid_format"))
            continue

        if not boxes:
            if not allow_empty:
                invalid_files.append((pair["label_path"], "empty_label"))
            continue

        for box in boxes:
            if box["class_id"] not in allowed_classes:
                invalid_files.append((pair["label_path"], f"invalid_class_{box['class_id']}"))
                break

    if invalid_files:
        print("=" * 100)
        print(f"[라벨 검증 오류] {name}")
        for file_path, reason in invalid_files[:30]:
            print(file_path, reason)
        raise RuntimeError(f"{name} 라벨에 문제가 있습니다.")


def validate_negative_pairs(pairs):
    non_empty = []

    for pair in pairs:
        try:
            text = pair["label_path"].read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            text = pair["label_path"].read_text(encoding="cp949").strip()

        if text != "":
            non_empty.append(pair["label_path"])

    if non_empty:
        print("=" * 100)
        print("[negative 오류] 빈 txt가 아닌 파일이 있습니다.")
        for x in non_empty[:30]:
            print(x)
        raise RuntimeError("negative 라벨 txt는 반드시 비어 있어야 합니다.")


# ============================================================
# 데이터 수집
# ============================================================

def collect_pairs_from_split_root(root: Path):
    """
    root/images/train, root/labels/train 구조에서 split별 쌍 수집
    """

    result = {}

    for split in ["train", "val", "test"]:
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split

        if not images_dir.exists():
            raise FileNotFoundError(f"images/{split} 폴더 없음: {images_dir}")

        if not labels_dir.exists():
            raise FileNotFoundError(f"labels/{split} 폴더 없음: {labels_dir}")

        image_files = get_image_files(images_dir)
        label_files = get_label_files(labels_dir)

        image_dict = {p.stem: p for p in image_files}
        label_dict = {p.stem: p for p in label_files}

        image_stems = set(image_dict.keys())
        label_stems = set(label_dict.keys())

        if image_stems != label_stems:
            raise RuntimeError(f"crack {split} 이미지/라벨 매칭 오류")

        pairs = []

        for stem in sorted(image_stems):
            pairs.append({
                "stem": stem,
                "image_path": image_dict[stem],
                "label_path": label_dict[stem],
                "source_root": root,
            })

        result[split] = pairs

    return result


def collect_pairs_from_root(root: Path):
    """
    root/images, root/labels 구조에서 이미지-라벨 쌍 수집
    """

    images_dir = root / "images"
    labels_dir = root / "labels"

    if not images_dir.exists():
        raise FileNotFoundError(f"images 폴더 없음: {images_dir}")

    if not labels_dir.exists():
        raise FileNotFoundError(f"labels 폴더 없음: {labels_dir}")

    image_files = get_image_files(images_dir)
    label_files = get_label_files(labels_dir)

    image_dict = {p.stem: p for p in image_files}
    label_dict = {p.stem: p for p in label_files}

    image_stems = set(image_dict.keys())
    label_stems = set(label_dict.keys())

    if image_stems != label_stems:
        raise RuntimeError(f"이미지/라벨 매칭 오류: {root}")

    pairs = []

    for stem in sorted(image_stems):
        pairs.append({
            "stem": stem,
            "image_path": image_dict[stem],
            "label_path": label_dict[stem],
            "source_root": root,
        })

    return pairs


# ============================================================
# 복사 함수
# ============================================================

def copy_pair_to_output(pair, split, output_stem, class_id, class_name, source_type, report_rows):
    src_img = pair["image_path"]
    src_lbl = pair["label_path"]

    dst_img = OUTPUT_IMAGES_ROOT / split / f"{output_stem}{src_img.suffix.lower()}"
    dst_lbl = OUTPUT_LABELS_ROOT / split / f"{output_stem}.txt"

    if dst_img.exists() or dst_lbl.exists():
        raise FileExistsError(f"출력 파일명이 중복됩니다: {output_stem}")

    shutil.copy2(src_img, dst_img)
    shutil.copy2(src_lbl, dst_lbl)

    report_rows.append({
        "split": split,
        "class_id": class_id,
        "class_name": class_name,
        "source_type": source_type,
        "augmentation": "",
        "original_image": str(src_img),
        "original_label": str(src_lbl),
        "output_image": str(dst_img),
        "output_label": str(dst_lbl),
        "output_stem": output_stem,
    })


# ============================================================
# class 4 crack 처리
# ============================================================

def process_class4_crack(report_rows):
    print("\n" + "=" * 100)
    print("[class 4] crack 처리")
    print("이미 분할된 class4_crack_20000_split을 그대로 사용합니다.")
    print("crack은 train/val/test 수량을 14000/4000/2000으로 강제하지 않습니다.")
    print("=" * 100)

    crack_split = collect_pairs_from_split_root(CRACK_SPLIT_ROOT)

    total_crack_count = 0

    for split in ["train", "val", "test"]:
        actual = len(crack_split[split])
        total_crack_count += actual

        print(f"crack {split}: {actual}장")

        if actual == 0:
            raise RuntimeError(f"crack {split} 폴더에 데이터가 없습니다.")

        validate_label_classes(crack_split[split], name=f"crack {split}")

        for i, pair in enumerate(crack_split[split], start=1):
            stem = f"c4_crack_{split}_{i:05d}"
            copy_pair_to_output(
                pair=pair,
                split=split,
                output_stem=stem,
                class_id=4,
                class_name="crack",
                source_type="crack_split",
                report_rows=report_rows
            )

        print(f"crack {split}: {actual}장 복사 완료")

    print("-" * 100)
    print(f"crack 전체 수량: {total_crack_count}")

    if total_crack_count != 20000:
        raise RuntimeError(
            f"crack 전체 수량이 20,000장이 아닙니다. 실제 {total_crack_count}장"
        )

    print("[OK] crack 전체 20,000장 확인 완료")


# ============================================================
# negative 처리
# ============================================================

def collect_all_negative_pairs():
    all_pairs = []

    for neg_folder in NEGATIVE_FOLDERS:
        pairs = collect_pairs_from_root(neg_folder)
        validate_negative_pairs(pairs)

        for p in pairs:
            p["negative_folder_name"] = neg_folder.name

        all_pairs.extend(pairs)

    return all_pairs


def split_negative_pairs(pairs):
    random.shuffle(pairs)

    n = len(pairs)
    train_n = int(n * 0.7)
    val_n = int(n * 0.2)

    return {
        "train": pairs[:train_n],
        "val": pairs[train_n:train_n + val_n],
        "test": pairs[train_n + val_n:],
    }


def process_negative(report_rows):
    print("\n" + "=" * 100)
    print("[negative 처리]")
    print("=" * 100)

    negative_pairs = collect_all_negative_pairs()
    negative_split = split_negative_pairs(negative_pairs)

    for split in ["train", "val", "test"]:
        pairs = negative_split[split]

        for i, pair in enumerate(pairs, start=1):
            stem = f"negative_{split}_{i:05d}"
            copy_pair_to_output(
                pair=pair,
                split=split,
                output_stem=stem,
                class_id=-1,
                class_name="negative",
                source_type="negative",
                report_rows=report_rows
            )

        print(f"negative {split}: {len(pairs)}장")


# ============================================================
# data.yaml 생성
# ============================================================

def write_data_yaml():
    content = f"""path: {OUTPUT_ROOT.as_posix()}

train: images/train
val: images/val
test: images/test

nc: 5

names:
  0: manhole
  1: pothole
  2: flood_area
  3: bollard
  4: crack
"""
    DATA_YAML.write_text(content, encoding="utf-8")


# ============================================================
# 최종 검증
# ============================================================

def get_class_distribution(label_files):
    counter = Counter()
    empty_count = 0
    invalid_line_count = 0

    for label_path in label_files:
        boxes, invalid_lines = read_yolo_label(label_path)

        if invalid_lines:
            invalid_line_count += len(invalid_lines)

        if not boxes:
            empty_count += 1
            continue

        for box in boxes:
            counter[box["class_id"]] += 1

    return dict(sorted(counter.items())), empty_count, invalid_line_count


def verify_final_dataset():
    rows = []

    print("\n" + "=" * 100)
    print("[최종 검증]")
    print("=" * 100)

    total_images = 0
    total_labels = 0

    for split in ["train", "val", "test"]:
        images_dir = OUTPUT_IMAGES_ROOT / split
        labels_dir = OUTPUT_LABELS_ROOT / split

        image_files = get_image_files(images_dir)
        label_files = get_label_files(labels_dir)

        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_files}

        matched = image_stems & label_stems
        missing_labels = image_stems - label_stems
        missing_images = label_stems - image_stems

        class_dist, empty_count, invalid_count = get_class_distribution(label_files)

        print("-" * 100)
        print(f"[{split}]")
        print(f"이미지 수: {len(image_files)}")
        print(f"라벨 수: {len(label_files)}")
        print(f"매칭 수: {len(matched)}")
        print(f"라벨 없는 이미지 수: {len(missing_labels)}")
        print(f"이미지 없는 라벨 수: {len(missing_images)}")
        print(f"빈 txt 수: {empty_count}")
        print(f"라벨 형식 오류 줄 수: {invalid_count}")
        print(f"class bbox 분포: {class_dist}")

        if missing_labels or missing_images:
            raise RuntimeError(f"{split} 이미지/라벨 매칭 오류")

        rows.append({
            "split": split,
            "image_count": len(image_files),
            "label_count": len(label_files),
            "matched_count": len(matched),
            "images_without_label_count": len(missing_labels),
            "labels_without_image_count": len(missing_images),
            "empty_label_count": empty_count,
            "invalid_label_line_count": invalid_count,
            "class_distribution": str(class_dist),
        })

        total_images += len(image_files)
        total_labels += len(label_files)

    print("-" * 100)
    print(f"전체 이미지 수: {total_images}")
    print(f"전체 라벨 수: {total_labels}")

    with open(FINAL_CHECK_CSV, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "split",
            "image_count",
            "label_count",
            "matched_count",
            "images_without_label_count",
            "labels_without_image_count",
            "empty_label_count",
            "invalid_label_line_count",
            "class_distribution",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 메인
# ============================================================

def main():
    random.seed(RANDOM_SEED)

    print("=" * 100)
    print("class 4 crack + negative 재시작")
    print("=" * 100)
    print(f"OUTPUT_ROOT: {OUTPUT_ROOT}")
    print("class 0, 1, 2, 3은 유지합니다.")
    print("class 4 crack과 negative만 다시 처리합니다.")
    print("원본 파일은 수정하지 않습니다.")
    print("=" * 100)

    ensure_output_dirs_exist()
    cleanup_class4_and_negative_outputs()

    report_rows = []

    process_class4_crack(report_rows)
    process_negative(report_rows)

    with open(RESUME_REPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "split",
            "class_id",
            "class_name",
            "source_type",
            "augmentation",
            "original_image",
            "original_label",
            "output_image",
            "output_label",
            "output_stem",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    write_data_yaml()
    verify_final_dataset()

    print("\n" + "=" * 100)
    print("class 4 crack + negative 처리 완료")
    print("=" * 100)
    print(f"최종 데이터셋: {OUTPUT_ROOT}")
    print(f"resume report: {RESUME_REPORT_CSV}")
    print(f"final check: {FINAL_CHECK_CSV}")
    print(f"data.yaml: {DATA_YAML}")


if __name__ == "__main__":
    main()