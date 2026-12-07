from pathlib import Path
import shutil


# ============================================================
# 1. 현재 SEG 데이터 경로
# ============================================================

# 이미지와 YOLO-Seg txt가 같이 들어있는 폴더
POS_MIXED_DIR = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\seg\labels"
)

# Negative 이미지만 들어있는 폴더
NEG_IMAGE_DIR = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\seg\01_negative"
)


# ============================================================
# 2. 새 YOLO-Seg Fine-tuning 데이터셋 저장 위치
# ============================================================

OUTPUT_ROOT = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\seg\finetune_seg"
)

TRAIN_IMAGE_DIR = OUTPUT_ROOT / "images" / "train"
TRAIN_LABEL_DIR = OUTPUT_ROOT / "labels" / "train"


# ============================================================
# 3. 이미지 확장자
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# 4. 출력 폴더 생성
# ============================================================

TRAIN_IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_LABEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 5. 경로 확인
# ============================================================

print("=" * 80)
print("YOLO Segmentation Fine-tuning Dataset Builder")
print("=" * 80)

if not POS_MIXED_DIR.exists():
    raise FileNotFoundError(
        f"Positive 폴더 없음:\n{POS_MIXED_DIR}"
    )

if not NEG_IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Negative 폴더 없음:\n{NEG_IMAGE_DIR}"
    )

print("[OK] Positive mixed folder")
print(POS_MIXED_DIR)

print()
print("[OK] Negative folder")
print(NEG_IMAGE_DIR)


# ============================================================
# 6. Positive 이미지 수집
# ============================================================

positive_images = []

for path in sorted(POS_MIXED_DIR.iterdir()):

    if not path.is_file():
        continue

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        positive_images.append(path)


# ============================================================
# 7. Positive 이미지 + txt 복사
# ============================================================

positive_count = 0
positive_with_label = 0
positive_empty_label = 0
positive_missing_label = 0

print()
print("=" * 80)
print("Positive 데이터 정리")
print("=" * 80)

for image_path in positive_images:

    label_path = (
        POS_MIXED_DIR
        / f"{image_path.stem}.txt"
    )

    # 이미지 복사
    target_image = (
        TRAIN_IMAGE_DIR
        / image_path.name
    )

    shutil.copy2(
        image_path,
        target_image
    )

    # 대응 라벨
    target_label = (
        TRAIN_LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    if label_path.exists():

        shutil.copy2(
            label_path,
            target_label
        )

        # 빈 라벨 여부 확인
        if label_path.stat().st_size == 0:
            positive_empty_label += 1

        else:
            positive_with_label += 1

    else:

        # 라벨이 없는 경우도 빈 txt 생성
        target_label.write_text(
            "",
            encoding="utf-8"
        )

        positive_missing_label += 1

        print(
            f"[주의] txt 없음 → 빈 txt 생성: "
            f"{image_path.name}"
        )

    positive_count += 1


# ============================================================
# 8. Negative 이미지 수집
# ============================================================

negative_images = []

for path in sorted(
    NEG_IMAGE_DIR.rglob("*")
):

    if not path.is_file():
        continue

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        negative_images.append(path)


# ============================================================
# 9. Negative 이미지 복사 + 빈 txt 생성
# ============================================================

negative_count = 0

print()
print("=" * 80)
print("Negative 데이터 정리")
print("=" * 80)

for index, image_path in enumerate(
    negative_images,
    start=1
):

    # 이름 충돌 방지
    new_stem = (
        f"negative_seg_0818_{index:04d}"
    )

    new_image_name = (
        new_stem
        + image_path.suffix.lower()
    )

    # 이미지 복사
    target_image = (
        TRAIN_IMAGE_DIR
        / new_image_name
    )

    shutil.copy2(
        image_path,
        target_image
    )

    # 빈 txt 생성
    target_label = (
        TRAIN_LABEL_DIR
        / f"{new_stem}.txt"
    )

    target_label.write_text(
        "",
        encoding="utf-8"
    )

    negative_count += 1


# ============================================================
# 10. Segmentation 라벨 형식 검사
#
# 형식:
# class_id x1 y1 x2 y2 x3 y3 ...
#
# class:
# 0 = linear
# 1 = alligator
# ============================================================

print()
print("=" * 80)
print("Segmentation 라벨 형식 검사")
print("=" * 80)

class_counts = {
    0: 0,
    1: 0,
}

invalid_labels = []

for label_path in sorted(
    TRAIN_LABEL_DIR.glob("*.txt")
):

    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    # Negative / empty label
    if not text:
        continue

    for line_number, line in enumerate(
        text.splitlines(),
        start=1
    ):

        parts = line.strip().split()

        # 최소:
        # class + 3개 polygon point
        # = 1 + 6좌표 = 7개 이상
        if len(parts) < 7:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    "polygon 좌표 개수 부족"
                )
            )

            continue

        try:
            class_id = int(
                float(parts[0])
            )

        except ValueError:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    "class_id 변환 실패"
                )
            )

            continue

        if class_id not in [0, 1]:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    f"잘못된 class_id={class_id}"
                )
            )

            continue

        # 좌표 개수가 짝수인지 검사
        coord_count = len(parts) - 1

        if coord_count % 2 != 0:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    "polygon 좌표 수가 홀수"
                )
            )

            continue

        # 좌표가 0~1 범위인지 검사
        try:
            coords = [
                float(x)
                for x in parts[1:]
            ]

        except ValueError:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    "좌표 숫자 변환 실패"
                )
            )

            continue

        out_of_range = [
            x
            for x in coords
            if x < 0 or x > 1
        ]

        if out_of_range:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    "0~1 범위 밖 좌표 존재"
                )
            )

            continue

        class_counts[class_id] += 1


# ============================================================
# 11. 이미지-라벨 1:1 확인
# ============================================================

train_images = sorted(
    p
    for p in TRAIN_IMAGE_DIR.iterdir()
    if p.is_file()
    and p.suffix.lower() in IMAGE_EXTENSIONS
)

train_labels = sorted(
    TRAIN_LABEL_DIR.glob("*.txt")
)

missing_labels = []

for image_path in train_images:

    expected_label = (
        TRAIN_LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    if not expected_label.exists():

        missing_labels.append(
            image_path.name
        )


# ============================================================
# 12. 빈 txt 개수 확인
# ============================================================

empty_label_count = 0
nonempty_label_count = 0

for label_path in train_labels:

    if label_path.stat().st_size == 0:
        empty_label_count += 1

    else:
        nonempty_label_count += 1


# ============================================================
# 13. data.yaml 생성
#
# val은 나중에 기존 SEG validation 경로 확정 후 연결
# ============================================================

yaml_content = f"""train: {TRAIN_IMAGE_DIR.as_posix()}

nc: 2

names:
  0: linear
  1: alligator
"""

yaml_path = (
    OUTPUT_ROOT
    / "data.yaml"
)

yaml_path.write_text(
    yaml_content,
    encoding="utf-8"
)


# ============================================================
# 14. summary 생성
# ============================================================

summary_text = f"""
YOLO Segmentation Fine-tuning Dataset
============================================================

[Class]

0 = linear
1 = alligator


[Positive source]

{POS_MIXED_DIR}


[Negative source]

{NEG_IMAGE_DIR}


[Train output]

Images:
{TRAIN_IMAGE_DIR}

Labels:
{TRAIN_LABEL_DIR}


[Counts]

Positive 전체 이미지:
{positive_count}

Positive 실제 라벨 있음:
{positive_with_label}

Positive 빈 txt:
{positive_empty_label}

Positive txt 원래 없음 → 빈 txt 생성:
{positive_missing_label}

Negative 이미지:
{negative_count}

전체 train 이미지:
{len(train_images)}

전체 train txt:
{len(train_labels)}

전체 비어있는 txt:
{empty_label_count}

전체 실제 라벨 txt:
{nonempty_label_count}


[Instance count]

linear:
{class_counts[0]}

alligator:
{class_counts[1]}


[중요]

- 기존 SEG best.pt는 변경하지 않음
- 새 데이터는 train용으로만 정리
- Negative 이미지는 빈 txt 자동 생성
- 클래스 순서는 0 linear / 1 alligator
- val 경로는 기존 SEG validation 경로 확인 후 data.yaml에 추가 필요
============================================================
"""

summary_path = (
    OUTPUT_ROOT
    / "dataset_summary.txt"
)

summary_path.write_text(
    summary_text.strip(),
    encoding="utf-8-sig"
)


# ============================================================
# 15. 결과 출력
# ============================================================

print()
print("=" * 80)
print("SEG Fine-tuning Dataset 생성 완료")
print("=" * 80)

print()

print("[Positive]")
print(
    f"전체 이미지: {positive_count}"
)

print(
    f"실제 라벨 있음: {positive_with_label}"
)

print(
    f"원래 빈 txt: {positive_empty_label}"
)

print(
    f"txt 없음 → 빈 txt 생성: "
    f"{positive_missing_label}"
)

print()

print("[Negative]")
print(
    f"이미지: {negative_count}"
)

print(
    f"빈 txt 자동 생성: {negative_count}"
)

print()

print("[전체 TRAIN]")
print(
    f"이미지: {len(train_images)}"
)

print(
    f"txt: {len(train_labels)}"
)

print(
    f"빈 txt: {empty_label_count}"
)

print(
    f"라벨 있는 txt: {nonempty_label_count}"
)

print()

print("[Instance]")
print(
    f"0 linear: {class_counts[0]}"
)

print(
    f"1 alligator: {class_counts[1]}"
)

print()

if missing_labels:

    print(
        f"[경고] 대응 txt 없는 이미지: "
        f"{len(missing_labels)}장"
    )

else:

    print(
        "[OK] 모든 이미지에 대응 txt 존재"
    )

print()

if invalid_labels:

    print(
        f"[경고] 이상 라벨 "
        f"{len(invalid_labels)}건 발견"
    )

    for item in invalid_labels[:20]:
        print(item)

else:

    print(
        "[OK] YOLO Seg 라벨 형식 정상"
    )

print()

print("새 데이터셋:")
print(
    OUTPUT_ROOT
)

print()

print("data.yaml:")
print(
    yaml_path
)

print()

print("요약 파일:")
print(
    summary_path
)

print("=" * 80)