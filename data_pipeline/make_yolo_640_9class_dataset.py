from pathlib import Path
import shutil
import csv
from collections import defaultdict

# ============================================================
# 기존 7개 클래스 YOLO_640 + 추가 2개 클래스 crack_bollard 병합 코드
# ------------------------------------------------------------
# 입력 1: D:\Hanium_Bike_AI\05_datasets\YOLO_640
#   class 0~6 그대로 유지
#
# 입력 2: D:\Hanium_Bike_AI\05_datasets\crack_bollard_merged
#   기존 라벨 0: crack   -> 최종 라벨 7: crack
#   기존 라벨 1: bollard -> 최종 라벨 8: bollard
#
# 출력: D:\Hanium_Bike_AI\05_datasets\YOLO_640_9CLASS
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

SRC_7CLASS_DIR = BASE_DIR / "05_datasets" / "YOLO_640"
SRC_EXTRA_DIR = BASE_DIR / "05_datasets" / "crack_bollard_merged"

OUT_DIR = BASE_DIR / "05_datasets" / "YOLO_640_9CLASS"

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

CLEAR_OUTPUT = True

# 기존 7개 클래스
CLASS_NAMES_9 = [
    "manhole",          # 0
    "pothole",          # 1
    "flood_area",       # 2
    "box",              # 3
    "water_container",  # 4
    "kickboard",        # 5
    "trash_pile",       # 6
    "crack",            # 7
    "bollard",          # 8
]

# 추가 2클래스 라벨 변환 규칙
# crack_bollard_merged 내부 기준:
# 0: crack   -> 7
# 1: bollard -> 8
EXTRA_CLASS_REMAP = {
    0: 7,
    1: 8,
}


def collect_images(image_dir: Path):
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(set(files))


def read_yolo_label(label_path: Path):
    """
    YOLO txt 라벨 읽기
    형식: class x_center y_center width height
    """
    rows = []

    with open(label_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"라벨 형식 오류: {label_path}, line {line_num}: {line}")

            cls_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])

            rows.append((cls_id, x, y, w, h))

    return rows


def write_yolo_label(label_path: Path, rows):
    label_path.parent.mkdir(parents=True, exist_ok=True)

    with open(label_path, "w", encoding="utf-8") as f:
        for cls_id, x, y, w, h in rows:
            f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def write_data_yaml():
    yaml_path = OUT_DIR / "data.yaml"

    names_text = "\n".join(
        [f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES_9)]
    )

    yaml_text = f"""path: {OUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 9

names:
{names_text}
"""

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    return yaml_path


def copy_one_dataset(
    source_name: str,
    source_dir: Path,
    split: str,
    out_image_dir: Path,
    out_label_dir: Path,
    writer,
    start_index: int,
    label_mode: str,
    class_counts: dict,
):
    """
    label_mode:
    - "keep_7class": 기존 7개 클래스 라벨 0~6 그대로 사용
    - "remap_extra": 추가 2개 클래스 라벨 0,1을 7,8로 변환
    """

    src_image_dir = source_dir / "images" / split
    src_label_dir = source_dir / "labels" / split

    if not src_image_dir.exists():
        raise FileNotFoundError(f"이미지 폴더 없음: {src_image_dir}")

    if not src_label_dir.exists():
        raise FileNotFoundError(f"라벨 폴더 없음: {src_label_dir}")

    image_files = collect_images(src_image_dir)

    created = 0
    skipped_no_label = 0
    skipped_empty_label = 0

    current_index = start_index

    for src_img in image_files:
        src_label = src_label_dir / f"{src_img.stem}.txt"

        if not src_label.exists():
            skipped_no_label += 1
            if skipped_no_label <= 10:
                print(f"[{source_name}][{split}] 라벨 없음 건너뜀: {src_img.name}")
            continue

        rows = read_yolo_label(src_label)

        if len(rows) == 0:
            skipped_empty_label += 1
            if skipped_empty_label <= 10:
                print(f"[{source_name}][{split}] 빈 라벨 건너뜀: {src_label.name}")
            continue

        converted_rows = []

        for cls_id, x, y, w, h in rows:
            if label_mode == "keep_7class":
                if cls_id < 0 or cls_id > 6:
                    raise ValueError(f"기존 7클래스 라벨에 허용 불가 class id={cls_id}: {src_label}")
                new_cls = cls_id

            elif label_mode == "remap_extra":
                if cls_id not in EXTRA_CLASS_REMAP:
                    raise ValueError(f"추가 2클래스 라벨에 허용 불가 class id={cls_id}: {src_label}")
                new_cls = EXTRA_CLASS_REMAP[cls_id]

            else:
                raise ValueError(f"알 수 없는 label_mode: {label_mode}")

            # YOLO 좌표 범위 기본 검사
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                raise ValueError(f"YOLO 좌표 범위 오류: {src_label}, {cls_id} {x} {y} {w} {h}")

            converted_rows.append((new_cls, x, y, w, h))
            class_counts[split][new_cls] += 1

        current_index += 1
        new_stem = f"{split}_{current_index:06d}"

        new_img = out_image_dir / f"{new_stem}{src_img.suffix.lower()}"
        new_label = out_label_dir / f"{new_stem}.txt"

        shutil.copy2(src_img, new_img)
        write_yolo_label(new_label, converted_rows)

        if not new_img.exists():
            raise FileNotFoundError(f"이미지 복사 실패: {new_img}")

        if not new_label.exists():
            raise FileNotFoundError(f"라벨 생성 실패: {new_label}")

        writer.writerow([
            split,
            source_name,
            label_mode,
            new_img.as_posix(),
            new_label.as_posix(),
            src_img.as_posix(),
            src_label.as_posix(),
        ])

        created += 1

        if created % 5000 == 0:
            print(f"[{source_name}][{split}] {created}개 복사 완료")

    return {
        "next_index": current_index,
        "created": created,
        "skipped_no_label": skipped_no_label,
        "skipped_empty_label": skipped_empty_label,
        "source_image_count": len(image_files),
    }


def verify_split(split: str):
    image_dir = OUT_DIR / "images" / split
    label_dir = OUT_DIR / "labels" / split

    image_files = collect_images(image_dir)
    label_files = sorted(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    only_images = sorted(image_stems - label_stems)
    only_labels = sorted(label_stems - image_stems)
    matched = image_stems & label_stems

    return {
        "image_count": len(image_files),
        "label_count": len(label_files),
        "matched_count": len(matched),
        "only_images": only_images,
        "only_labels": only_labels,
    }


def main():
    print("=" * 80)
    print("YOLO 640 9CLASS 데이터셋 생성 시작")
    print("=" * 80)
    print(f"기존 7클래스 데이터셋: {SRC_7CLASS_DIR}")
    print(f"추가 2클래스 데이터셋: {SRC_EXTRA_DIR}")
    print(f"출력 데이터셋: {OUT_DIR}")
    print("=" * 80)

    if not SRC_7CLASS_DIR.exists():
        raise FileNotFoundError(f"기존 7클래스 데이터셋 없음: {SRC_7CLASS_DIR}")

    if not SRC_EXTRA_DIR.exists():
        raise FileNotFoundError(f"추가 2클래스 데이터셋 없음: {SRC_EXTRA_DIR}")

    if CLEAR_OUTPUT and OUT_DIR.exists():
        print(f"기존 출력 폴더 삭제: {OUT_DIR}")
        shutil.rmtree(OUT_DIR)

    mapping_dir = OUT_DIR / "mapping"
    mapping_dir.mkdir(parents=True, exist_ok=True)

    total_created = 0
    total_skipped = 0

    class_counts = {
        split: defaultdict(int) for split in SPLITS
    }

    for split in SPLITS:
        print()
        print("-" * 80)
        print(f"[{split}] 병합 시작")
        print("-" * 80)

        out_image_dir = OUT_DIR / "images" / split
        out_label_dir = OUT_DIR / "labels" / split
        out_image_dir.mkdir(parents=True, exist_ok=True)
        out_label_dir.mkdir(parents=True, exist_ok=True)

        mapping_csv = mapping_dir / f"{split}_mapping.csv"

        with open(mapping_csv, "w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "split",
                "source_name",
                "label_mode",
                "new_image",
                "new_label",
                "old_image",
                "old_label",
            ])

            running_index = 0

            # 1) 기존 7개 클래스 복사
            result_7 = copy_one_dataset(
                source_name="YOLO_640_7class",
                source_dir=SRC_7CLASS_DIR,
                split=split,
                out_image_dir=out_image_dir,
                out_label_dir=out_label_dir,
                writer=writer,
                start_index=running_index,
                label_mode="keep_7class",
                class_counts=class_counts,
            )

            running_index = result_7["next_index"]

            # 2) 추가 2개 클래스 복사 + 0,1 -> 7,8 변환
            result_extra = copy_one_dataset(
                source_name="crack_bollard_extra",
                source_dir=SRC_EXTRA_DIR,
                split=split,
                out_image_dir=out_image_dir,
                out_label_dir=out_label_dir,
                writer=writer,
                start_index=running_index,
                label_mode="remap_extra",
                class_counts=class_counts,
            )

            running_index = result_extra["next_index"]

        split_created = result_7["created"] + result_extra["created"]
        split_skipped = (
            result_7["skipped_no_label"]
            + result_7["skipped_empty_label"]
            + result_extra["skipped_no_label"]
            + result_extra["skipped_empty_label"]
        )

        total_created += split_created
        total_skipped += split_skipped

        print()
        print(f"[{split}] 완료")
        print(f"기존 7클래스 원본 이미지 수: {result_7['source_image_count']}")
        print(f"기존 7클래스 생성 수: {result_7['created']}")
        print(f"추가 2클래스 원본 이미지 수: {result_extra['source_image_count']}")
        print(f"추가 2클래스 생성 수: {result_extra['created']}")
        print(f"총 생성 수: {split_created}")
        print(f"총 건너뜀 수: {split_skipped}")
        print(f"매핑 파일: {mapping_csv}")

        print()
        print(f"[{split}] 클래스별 객체 수")
        for class_id in range(9):
            print(f"  {class_id:>2} {CLASS_NAMES_9[class_id]:<18}: {class_counts[split][class_id]}")

    yaml_path = write_data_yaml()

    print()
    print("=" * 80)
    print("생성 후 이미지-라벨 매칭 검증")
    print("=" * 80)

    total_problem = 0
    total_images = 0
    total_labels = 0
    total_matched = 0

    for split in SPLITS:
        result = verify_split(split)

        print()
        print(f"[{split}]")
        print(f"이미지 수: {result['image_count']}")
        print(f"라벨 수: {result['label_count']}")
        print(f"매칭 수: {result['matched_count']}")
        print(f"이미지만 있고 라벨 없는 수: {len(result['only_images'])}")
        print(f"라벨만 있고 이미지 없는 수: {len(result['only_labels'])}")

        if result["only_images"]:
            print("이미지만 있는 예시:")
            for name in result["only_images"][:10]:
                print(f"  {name}")

        if result["only_labels"]:
            print("라벨만 있는 예시:")
            for name in result["only_labels"][:10]:
                print(f"  {name}")

        total_problem += len(result["only_images"]) + len(result["only_labels"])
        total_images += result["image_count"]
        total_labels += result["label_count"]
        total_matched += result["matched_count"]

    print()
    print("=" * 80)
    print("YOLO 640 9CLASS 데이터셋 생성 완료")
    print("=" * 80)
    print(f"출력 폴더: {OUT_DIR}")
    print(f"data.yaml: {yaml_path}")
    print(f"총 생성 이미지/라벨 수: {total_created}")
    print(f"총 건너뜀 수: {total_skipped}")
    print(f"전체 이미지 수: {total_images}")
    print(f"전체 라벨 수: {total_labels}")
    print(f"전체 매칭 수: {total_matched}")
    print(f"총 매칭 문제 수: {total_problem}")

    if total_problem == 0 and total_images == total_labels == total_matched:
        print("최종 결과: 정상")
        print("9개 클래스 이미지와 라벨이 모두 1:1로 매칭됩니다.")
    else:
        print("최종 결과: 확인 필요")
        print("이미지와 라벨이 맞지 않는 항목이 있습니다.")

    print("=" * 80)


if __name__ == "__main__":
    main()