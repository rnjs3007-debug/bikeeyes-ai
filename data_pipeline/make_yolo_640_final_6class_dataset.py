from pathlib import Path
import shutil
import csv
from collections import defaultdict

# ============================================================
# YOLO 640 FINAL 6CLASS 데이터셋 생성 코드
# ------------------------------------------------------------
# 입력:
#   D:\Hanium_Bike_AI\05_datasets\YOLO_640_9CLASS
#
# 기존 9개 클래스:
#   0 manhole
#   1 pothole
#   2 flood_area
#   3 box              -> 제외
#   4 water_container  -> 유지, 새 3
#   5 kickboard        -> 제외
#   6 trash_pile       -> 제외
#   7 crack            -> 유지, 새 4
#   8 bollard          -> 유지, 새 5
#
# 출력:
#   D:\Hanium_Bike_AI\05_datasets\YOLO_640_FINAL_6CLASS
#
# 기능:
# - 제외 클래스가 들어간 라벨 줄 삭제
# - 남은 클래스 번호를 0~5로 재매핑
# - 라벨이 비게 된 이미지는 제외
# - 이미지/라벨 파일명을 영문/숫자 기반으로 새로 정리
# - data.yaml 자동 생성
# - 이미지/라벨 1:1 매칭 검증
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

SRC_DIR = BASE_DIR / "05_datasets" / "YOLO_640_9CLASS"
OUT_DIR = BASE_DIR / "05_datasets" / "YOLO_640_FINAL_6CLASS"

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

CLEAR_OUTPUT = True

# 기존 9클래스에서 최종 6클래스로 변환
# 기존 class id -> 새 class id
CLASS_REMAP = {
    0: 0,  # manhole
    1: 1,  # pothole
    2: 2,  # flood_area
    4: 3,  # water_container
    7: 4,  # crack
    8: 5,  # bollard
}

REMOVED_CLASSES = {
    3: "box",
    5: "kickboard",
    6: "trash_pile",
}

FINAL_CLASS_NAMES = [
    "manhole",
    "pothole",
    "flood_area",
    "water_container",
    "crack",
    "bollard",
]


def collect_images(image_dir: Path):
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(set(files))


def read_yolo_label(label_path: Path):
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
        [f"  {idx}: {name}" for idx, name in enumerate(FINAL_CLASS_NAMES)]
    )

    yaml_text = f"""path: {OUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {len(FINAL_CLASS_NAMES)}

names:
{names_text}
"""

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    return yaml_path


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


def process_split(split: str, class_counts: dict):
    src_image_dir = SRC_DIR / "images" / split
    src_label_dir = SRC_DIR / "labels" / split

    out_image_dir = OUT_DIR / "images" / split
    out_label_dir = OUT_DIR / "labels" / split
    mapping_dir = OUT_DIR / "mapping"

    if not src_image_dir.exists():
        raise FileNotFoundError(f"원본 이미지 폴더 없음: {src_image_dir}")

    if not src_label_dir.exists():
        raise FileNotFoundError(f"원본 라벨 폴더 없음: {src_label_dir}")

    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    mapping_dir.mkdir(parents=True, exist_ok=True)

    mapping_csv = mapping_dir / f"{split}_mapping.csv"

    image_files = collect_images(src_image_dir)

    created_count = 0
    skipped_no_label = 0
    skipped_empty_after_filter = 0
    removed_object_counts = defaultdict(int)

    with open(mapping_csv, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "split",
            "new_image",
            "new_label",
            "old_image",
            "old_label",
            "kept_objects",
            "removed_objects",
        ])

        for src_img in image_files:
            src_label = src_label_dir / f"{src_img.stem}.txt"

            if not src_label.exists():
                skipped_no_label += 1
                if skipped_no_label <= 10:
                    print(f"[{split}] 라벨 없음 건너뜀: {src_img.name}")
                continue

            rows = read_yolo_label(src_label)

            converted_rows = []
            removed_count = 0

            for cls_id, x, y, w, h in rows:
                if cls_id in CLASS_REMAP:
                    new_cls = CLASS_REMAP[cls_id]

                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                        raise ValueError(f"YOLO 좌표 범위 오류: {src_label}, {cls_id} {x} {y} {w} {h}")

                    converted_rows.append((new_cls, x, y, w, h))
                    class_counts[split][new_cls] += 1

                elif cls_id in REMOVED_CLASSES:
                    removed_count += 1
                    removed_object_counts[cls_id] += 1

                else:
                    raise ValueError(f"알 수 없는 class id={cls_id}: {src_label}")

            # 제외 클래스만 있어서 남은 객체가 없으면 이미지 자체 제외
            if len(converted_rows) == 0:
                skipped_empty_after_filter += 1
                continue

            created_count += 1

            # 파일명 새로 정리
            new_stem = f"{split}_{created_count:06d}"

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
                new_img.as_posix(),
                new_label.as_posix(),
                src_img.as_posix(),
                src_label.as_posix(),
                len(converted_rows),
                removed_count,
            ])

            if created_count % 5000 == 0:
                print(f"[{split}] {created_count}개 생성 완료")

    return {
        "source_image_count": len(image_files),
        "created_count": created_count,
        "skipped_no_label": skipped_no_label,
        "skipped_empty_after_filter": skipped_empty_after_filter,
        "removed_object_counts": dict(removed_object_counts),
        "mapping_csv": mapping_csv,
    }


def main():
    print("=" * 80)
    print("YOLO 640 FINAL 6CLASS 데이터셋 생성 시작")
    print("=" * 80)
    print(f"원본 9클래스 데이터셋: {SRC_DIR}")
    print(f"출력 6클래스 데이터셋: {OUT_DIR}")
    print()
    print("제외 클래스:")
    for old_id, name in REMOVED_CLASSES.items():
        print(f"  기존 {old_id}: {name}")
    print()
    print("유지/재매핑 클래스:")
    for old_id, new_id in CLASS_REMAP.items():
        print(f"  기존 {old_id} -> 새 {new_id}: {FINAL_CLASS_NAMES[new_id]}")
    print("=" * 80)

    if not SRC_DIR.exists():
        raise FileNotFoundError(f"원본 9클래스 데이터셋이 없습니다: {SRC_DIR}")

    if CLEAR_OUTPUT and OUT_DIR.exists():
        print(f"기존 출력 폴더 삭제: {OUT_DIR}")
        shutil.rmtree(OUT_DIR)

    total_created = 0
    total_skipped = 0

    class_counts = {
        split: defaultdict(int) for split in SPLITS
    }

    for split in SPLITS:
        print()
        print("-" * 80)
        print(f"[{split}] 처리 시작")
        print("-" * 80)

        result = process_split(split, class_counts)

        split_skipped = result["skipped_no_label"] + result["skipped_empty_after_filter"]
        total_created += result["created_count"]
        total_skipped += split_skipped

        print()
        print(f"[{split}] 완료")
        print(f"원본 이미지 수: {result['source_image_count']}")
        print(f"생성 이미지/라벨 수: {result['created_count']}")
        print(f"라벨 없음 건너뜀 수: {result['skipped_no_label']}")
        print(f"필터 후 빈 라벨로 제외된 이미지 수: {result['skipped_empty_after_filter']}")
        print(f"매핑 파일: {result['mapping_csv']}")

        print()
        print(f"[{split}] 제거된 객체 수")
        for old_id, name in REMOVED_CLASSES.items():
            count = result["removed_object_counts"].get(old_id, 0)
            print(f"  기존 {old_id} {name:<12}: {count}")

        print()
        print(f"[{split}] 최종 클래스별 객체 수")
        for new_id, name in enumerate(FINAL_CLASS_NAMES):
            print(f"  새 {new_id} {name:<18}: {class_counts[split][new_id]}")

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
    print("YOLO 640 FINAL 6CLASS 데이터셋 생성 완료")
    print("=" * 80)
    print(f"출력 폴더: {OUT_DIR}")
    print(f"data.yaml: {yaml_path}")
    print(f"총 생성 이미지/라벨 수: {total_created}")
    print(f"총 제외/건너뜀 이미지 수: {total_skipped}")
    print(f"전체 이미지 수: {total_images}")
    print(f"전체 라벨 수: {total_labels}")
    print(f"전체 매칭 수: {total_matched}")
    print(f"총 매칭 문제 수: {total_problem}")

    if total_problem == 0 and total_images == total_labels == total_matched:
        print("최종 결과: 정상")
        print("6개 클래스 이미지와 라벨이 모두 1:1로 매칭됩니다.")
    else:
        print("최종 결과: 확인 필요")
        print("이미지와 라벨이 맞지 않는 항목이 있습니다.")

    print("=" * 80)


if __name__ == "__main__":
    main()