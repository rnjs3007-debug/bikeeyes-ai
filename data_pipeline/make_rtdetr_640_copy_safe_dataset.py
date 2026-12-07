from pathlib import Path
import shutil
import csv

# ============================================================
# RT-DETR 실제 복사본 SAFE 데이터셋 생성 코드
# ------------------------------------------------------------
# 목적:
# - 기존 YOLO_640 원본은 건드리지 않음
# - RT-DETR 전용 실제 복사본 데이터셋 생성
# - 긴 파일명/한글 파일명 문제 방지를 위해 단순 파일명으로 변경
# - 이미지와 라벨을 train_000001.jpg / train_000001.txt 형식으로 1:1 복사
# - 라벨 없는 이미지는 제외
# - Windows에서 .jpg / .JPG 중복 검색으로 2배 생성되는 문제 방지
# - 생성 후 이미지/라벨 매칭 검증까지 수행
# ============================================================

# ============================================================
# 1. 기본 경로 설정
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

# 원본 YOLO 학습 데이터셋
SOURCE_DIR = BASE_DIR / "05_datasets" / "YOLO_640"

# 새로 생성할 RT-DETR 전용 실제 복사본 데이터셋
OUT_DIR = BASE_DIR / "05_datasets" / "RTDETR_640_COPY_SAFE"

SPLITS = ["train", "val", "test"]

# 중요:
# Windows에서는 .jpg와 .JPG 검색이 같은 파일을 중복으로 잡을 수 있음.
# 그래서 소문자 확장자만 사용하고, collect_images()에서 중복 제거를 한 번 더 수행함.
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

CLASS_NAMES = [
    "manhole",
    "pothole",
    "flood_area",
    "box",
    "water_container",
    "kickboard",
    "trash_pile",
]

# True이면 기존 RTDETR_640_COPY_SAFE 폴더를 완전히 삭제하고 다시 생성
CLEAR_OUTPUT = True


# ============================================================
# 2. 이미지 수집 함수
# ============================================================

def collect_images(image_dir: Path):
    """
    이미지 폴더에서 jpg/jpeg/png 이미지를 수집한다.
    Windows 대소문자 중복 검색 문제를 막기 위해 set()으로 중복 제거한다.
    """
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    # 중복 제거
    image_files = sorted(set(image_files))

    return image_files


# ============================================================
# 3. data.yaml 생성 함수
# ============================================================

def write_data_yaml():
    yaml_path = OUT_DIR / "data.yaml"

    names_text = "\n".join(
        [f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)]
    )

    yaml_text = f"""path: {OUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {len(CLASS_NAMES)}

names:
{names_text}
"""

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    return yaml_path


# ============================================================
# 4. split별 이미지-라벨 매칭 검증 함수
# ============================================================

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


# ============================================================
# 5. 메인 처리
# ============================================================

def main():
    print("=" * 80)
    print("RT-DETR 640 COPY SAFE 데이터셋 생성 시작")
    print("=" * 80)
    print(f"원본 데이터셋: {SOURCE_DIR}")
    print(f"출력 데이터셋: {OUT_DIR}")
    print("이미지 생성 방식: 실제 복사")
    print("확장자 중복 방지: 적용")
    print("=" * 80)

    # 원본 YOLO_640 폴더 확인
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"원본 YOLO_640 폴더가 없습니다: {SOURCE_DIR}")

    # 기존 출력 폴더 삭제
    if CLEAR_OUTPUT and OUT_DIR.exists():
        print(f"기존 출력 폴더 삭제: {OUT_DIR}")
        shutil.rmtree(OUT_DIR)

    total_created = 0
    total_skipped = 0

    # --------------------------------------------------------
    # train / val / test 각각 처리
    # --------------------------------------------------------
    for split in SPLITS:
        print()
        print("-" * 80)
        print(f"[{split}] 처리 시작")
        print("-" * 80)

        src_image_dir = SOURCE_DIR / "images" / split
        src_label_dir = SOURCE_DIR / "labels" / split

        out_image_dir = OUT_DIR / "images" / split
        out_label_dir = OUT_DIR / "labels" / split
        mapping_dir = OUT_DIR / "mapping"

        # 원본 폴더 확인
        if not src_image_dir.exists():
            raise FileNotFoundError(f"원본 이미지 폴더가 없습니다: {src_image_dir}")

        if not src_label_dir.exists():
            raise FileNotFoundError(f"원본 라벨 폴더가 없습니다: {src_label_dir}")

        # 출력 폴더 생성
        out_image_dir.mkdir(parents=True, exist_ok=True)
        out_label_dir.mkdir(parents=True, exist_ok=True)
        mapping_dir.mkdir(parents=True, exist_ok=True)

        mapping_csv = mapping_dir / f"{split}_mapping.csv"

        image_files = collect_images(src_image_dir)

        created_count = 0
        skipped_count = 0

        print(f"원본 이미지 검색 수: {len(image_files)}")

        with open(mapping_csv, "w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "split",
                "new_image",
                "new_label",
                "old_image",
                "old_label",
                "method"
            ])

            for src_img in image_files:
                src_label = src_label_dir / f"{src_img.stem}.txt"

                # 라벨 없는 이미지는 제외
                if not src_label.exists():
                    skipped_count += 1
                    if skipped_count <= 20:
                        print(f"[건너뜀] 라벨 없음: {src_img.name}")
                    continue

                # 실제 생성되는 파일 기준으로 번호 부여
                # 라벨 없는 이미지가 있어도 번호가 비지 않음
                created_count += 1
                new_stem = f"{split}_{created_count:06d}"

                # 원본 확장자 유지하되 소문자로 저장
                new_img = out_image_dir / f"{new_stem}{src_img.suffix.lower()}"
                new_label = out_label_dir / f"{new_stem}.txt"

                # 실제 파일 복사
                shutil.copy2(src_img, new_img)
                shutil.copy2(src_label, new_label)

                # 복사 직후 존재 확인
                if not new_img.exists():
                    raise FileNotFoundError(f"이미지 복사 실패: {new_img}")

                if not new_label.exists():
                    raise FileNotFoundError(f"라벨 복사 실패: {new_label}")

                writer.writerow([
                    split,
                    new_img.as_posix(),
                    new_label.as_posix(),
                    src_img.as_posix(),
                    src_label.as_posix(),
                    "copy"
                ])

                if created_count % 5000 == 0:
                    print(f"{split} 진행: {created_count}개 복사 완료")

        print()
        print(f"[{split}] 완료")
        print(f"원본 이미지 수: {len(image_files)}")
        print(f"생성 이미지/라벨 수: {created_count}")
        print(f"건너뜀 수: {skipped_count}")
        print(f"매핑 파일: {mapping_csv}")

        total_created += created_count
        total_skipped += skipped_count

    # --------------------------------------------------------
    # data.yaml 생성
    # --------------------------------------------------------
    yaml_path = write_data_yaml()

    # --------------------------------------------------------
    # 생성 후 검증
    # --------------------------------------------------------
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
    print("RT-DETR 640 COPY SAFE 데이터셋 생성 완료")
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
        print("이미지와 라벨이 모두 1:1로 매칭됩니다.")
    else:
        print("최종 결과: 확인 필요")
        print("이미지와 라벨이 맞지 않는 항목이 있습니다.")

    print("=" * 80)


if __name__ == "__main__":
    main()