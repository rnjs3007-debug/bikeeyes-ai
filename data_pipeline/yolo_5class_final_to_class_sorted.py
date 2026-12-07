import shutil
from pathlib import Path


# ============================================================
# YOLO train/val/test 데이터셋 → 클래스별 images/labels 복사
# ------------------------------------------------------------
# 원본:
#   D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final
#
# 원본 구조:
#   YOLO_640_5class_final
#   ├─ images
#   │  ├─ train
#   │  ├─ val
#   │  └─ test
#   ├─ labels
#   │  ├─ train
#   │  ├─ val
#   │  └─ test
#   └─ data.yaml
#
# 결과:
#   D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final_class_sorted
#
# 동작:
#   1) images/train 은 labels/train 하고만 대조
#   2) images/val   은 labels/val 하고만 대조
#   3) images/test  은 labels/test 하고만 대조
#   4) 라벨 txt 첫 번째 줄의 class_id 기준으로 클래스별 복사
#   5) 원본은 삭제/수정하지 않음
#
# 전제:
#   한 이미지당 클래스 1개만 있다고 가정
# ============================================================


DATASET_ROOT = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final")
OUTPUT_ROOT = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final_class_sorted")

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

# data.yaml을 자동으로 읽지 못할 때 사용할 기본 클래스명
# 실제 클래스명이 다르면 data.yaml을 먼저 확인하세요.
DEFAULT_CLASS_NAMES = {
    0: "class_0",
    1: "class_1",
    2: "class_2",
    3: "class_3",
    4: "class_4",
}


def safe_folder_name(name: str) -> str:
    invalid_chars = '<>:"/\\|?*'
    cleaned = name.strip()

    for ch in invalid_chars:
        cleaned = cleaned.replace(ch, "_")

    cleaned = cleaned.replace(" ", "_")

    if not cleaned:
        cleaned = "unknown"

    return cleaned


def read_class_names_from_yaml(yaml_path: Path):
    """
    PyYAML 없이 data.yaml의 names를 최대한 단순하게 읽습니다.

    지원 예:
      names:
        0: pothole
        1: manhole

      names: ['pothole', 'manhole']
      names: ["pothole", "manhole"]
    """
    if not yaml_path.exists():
        print(f"[경고] data.yaml 없음. 기본 class_번호 이름을 사용합니다: {yaml_path}")
        return DEFAULT_CLASS_NAMES.copy()

    text = yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    class_names = {}
    in_names_block = False

    for raw_line in text:
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        # names: [a, b, c] 형태
        if line.startswith("names:") and "[" in line and "]" in line:
            inside = line.split("[", 1)[1].rsplit("]", 1)[0]
            items = [
                item.strip().strip("'").strip('"')
                for item in inside.split(",")
                if item.strip()
            ]
            return {idx: item for idx, item in enumerate(items)}

        # names: 형태 시작
        if line.startswith("names:"):
            in_names_block = True
            continue

        if in_names_block:
            # 들여쓰기 없는 다음 최상위 키가 나오면 names 블록 종료
            if not raw_line.startswith((" ", "\t")):
                break

            # 0: crack 형태
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip().strip("'").strip('"')

                if key.isdigit():
                    class_names[int(key)] = value

    if class_names:
        return class_names

    print("[경고] data.yaml에서 names를 읽지 못했습니다. 기본 class_번호 이름을 사용합니다.")
    return DEFAULT_CLASS_NAMES.copy()


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def find_image_for_label(images_dir: Path, stem: str):
    """
    라벨 파일명과 같은 stem의 이미지 파일을 찾습니다.
    예:
      bike_001.txt → bike_001.jpg / bike_001.png
    """
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    # 확장자 대소문자 또는 예외 케이스 보완
    for path in images_dir.iterdir():
        if is_image_file(path) and path.stem == stem:
            return path

    return None


def read_first_class_id(label_path: Path):
    """
    YOLO txt 첫 번째 유효 줄의 첫 번째 값을 class_id로 읽습니다.
    빈 txt면 None 반환.
    """
    try:
        lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as e:
        print(f"[라벨 읽기 오류] {label_path} / {e}")
        return None

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if not parts:
            continue

        try:
            return int(float(parts[0]))
        except ValueError:
            print(f"[class_id 오류] {label_path} / line: {line}")
            return None

    return None


def unique_destination_path(dst_dir: Path, filename: str):
    """
    클래스별로 train/val/test를 합쳐 복사하므로
    같은 파일명이 있으면 덮어쓰지 않고 _dup1, _dup2를 붙입니다.
    """
    dst_path = dst_dir / filename

    if not dst_path.exists():
        return dst_path

    stem = Path(filename).stem
    suffix = Path(filename).suffix

    idx = 1
    while True:
        candidate = dst_dir / f"{stem}_dup{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def copy_pair_to_class_folder(image_path: Path, label_path: Path, class_id: int, class_names: dict):
    class_name = class_names.get(class_id, f"class_{class_id}")
    folder_name = f"{class_id}_{safe_folder_name(class_name)}"

    dst_images_dir = OUTPUT_ROOT / folder_name / "images"
    dst_labels_dir = OUTPUT_ROOT / folder_name / "labels"

    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    dst_image_path = unique_destination_path(dst_images_dir, image_path.name)
    dst_label_path = dst_labels_dir / f"{dst_image_path.stem}.txt"

    shutil.copy2(image_path, dst_image_path)
    shutil.copy2(label_path, dst_label_path)

    return folder_name


def process_split(split: str, class_names: dict):
    images_dir = DATASET_ROOT / "images" / split
    labels_dir = DATASET_ROOT / "labels" / split

    print("-" * 80)
    print(f"[{split}] 처리 시작")
    print(f"이미지 폴더: {images_dir}")
    print(f"라벨 폴더  : {labels_dir}")

    if not images_dir.exists():
        print(f"[건너뜀] 이미지 폴더 없음: {images_dir}")
        return {
            "split": split,
            "processed": 0,
            "copied": 0,
            "missing_image": 0,
            "empty_label": 0,
            "class_counts": {},
        }

    if not labels_dir.exists():
        print(f"[건너뜀] 라벨 폴더 없음: {labels_dir}")
        return {
            "split": split,
            "processed": 0,
            "copied": 0,
            "missing_image": 0,
            "empty_label": 0,
            "class_counts": {},
        }

    label_paths = sorted(labels_dir.glob("*.txt"))

    processed = 0
    copied = 0
    missing_image = 0
    empty_label = 0
    class_counts = {}

    for label_path in label_paths:
        processed += 1
        stem = label_path.stem

        image_path = find_image_for_label(images_dir, stem)

        if image_path is None:
            missing_image += 1
            print(f"[이미지 없음] {label_path.name}")
            continue

        class_id = read_first_class_id(label_path)

        if class_id is None:
            empty_label += 1
            print(f"[빈 라벨 또는 class_id 없음] {label_path.name}")
            continue

        folder_name = copy_pair_to_class_folder(
            image_path=image_path,
            label_path=label_path,
            class_id=class_id,
            class_names=class_names,
        )

        copied += 1
        class_counts[folder_name] = class_counts.get(folder_name, 0) + 1

    print(f"[{split}] 처리 라벨 수 : {processed}")
    print(f"[{split}] 복사 완료   : {copied}")
    print(f"[{split}] 이미지 없음 : {missing_image}")
    print(f"[{split}] 빈 라벨     : {empty_label}")

    if class_counts:
        print(f"[{split}] 클래스별 복사 수")
        for folder_name, count in sorted(class_counts.items()):
            print(f"  - {folder_name}: {count}")

    return {
        "split": split,
        "processed": processed,
        "copied": copied,
        "missing_image": missing_image,
        "empty_label": empty_label,
        "class_counts": class_counts,
    }


def write_summary(results, class_names):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_ROOT / "_class_sort_summary.txt"

    lines = []
    lines.append("YOLO train/val/test -> 클래스별 복사 결과")
    lines.append("=" * 80)
    lines.append(f"원본 폴더: {DATASET_ROOT}")
    lines.append(f"결과 폴더: {OUTPUT_ROOT}")
    lines.append("")
    lines.append("클래스 이름")
    for class_id, name in sorted(class_names.items()):
        lines.append(f"  {class_id}: {name}")
    lines.append("")

    total_processed = 0
    total_copied = 0
    total_missing = 0
    total_empty = 0
    merged_class_counts = {}

    for result in results:
        total_processed += result.get("processed", 0)
        total_copied += result.get("copied", 0)
        total_missing += result.get("missing_image", 0)
        total_empty += result.get("empty_label", 0)

        for cls, count in result.get("class_counts", {}).items():
            merged_class_counts[cls] = merged_class_counts.get(cls, 0) + count

    lines.append("전체 요약")
    lines.append(f"  처리 라벨 수 : {total_processed}")
    lines.append(f"  복사 완료   : {total_copied}")
    lines.append(f"  이미지 없음 : {total_missing}")
    lines.append(f"  빈 라벨     : {total_empty}")
    lines.append("")

    lines.append("클래스별 전체 복사 수")
    for cls, count in sorted(merged_class_counts.items()):
        lines.append(f"  {cls}: {count}")

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[요약 저장] {summary_path}")


def main():
    print("=" * 80)
    print("YOLO_640_5class_final 데이터셋 클래스별 복사 시작")
    print("=" * 80)
    print(f"원본 폴더: {DATASET_ROOT}")
    print(f"결과 폴더: {OUTPUT_ROOT}")

    if not DATASET_ROOT.exists():
        print(f"[오류] 원본 데이터셋 폴더가 없습니다: {DATASET_ROOT}")
        return

    class_names = read_class_names_from_yaml(DATASET_ROOT / "data.yaml")

    print("-" * 80)
    print("클래스 매핑")
    for class_id, name in sorted(class_names.items()):
        print(f"  {class_id}: {name}")

    results = []

    for split in SPLITS:
        result = process_split(split, class_names)
        results.append(result)

    write_summary(results, class_names)

    print("=" * 80)
    print("클래스별 복사 완료")
    print(f"결과 폴더: {OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    main()
