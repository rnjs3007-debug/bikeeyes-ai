from pathlib import Path
import shutil


# ============================================================
# 1. 새로 추가할 Positive 이미지 / 라벨
# ============================================================

POS_IMAGE_DIR = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\detect\02_relabel\export\images"
)

POS_LABEL_DIR = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\detect\02_relabel\export\labels_remapped"
)


# ============================================================
# 2. 새로 추가할 Negative 이미지
# ============================================================

NEG_IMAGE_DIR = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\detect\01_negative"
)


# ============================================================
# 3. 기존 4-class YOLO validation dataset
#    기존 모델 성능 비교용으로 그대로 사용
# ============================================================

OLD_VAL_IMAGE_DIR = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road"
    r"\last_yolo_0704\use\finetune_4class_no_crack"
    r"\images\val"
)

OLD_VAL_LABEL_DIR = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road"
    r"\last_yolo_0704\use\finetune_4class_no_crack"
    r"\labels\val"
)


# ============================================================
# 4. 새 Fine-tuning dataset 저장 위치
# ============================================================

OUTPUT_ROOT = Path(
    r"C:\Users\ai\Desktop\AR\260818\crack_finetune\detect\finetune_detect"
)

TRAIN_IMAGE_DIR = OUTPUT_ROOT / "images" / "train"
TRAIN_LABEL_DIR = OUTPUT_ROOT / "labels" / "train"


# ============================================================
# 5. 이미지 확장자
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# 6. 출력 폴더 생성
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
# 7. 원본 경로 검사
# ============================================================

required_dirs = {
    "Positive 이미지": POS_IMAGE_DIR,
    "Positive 라벨": POS_LABEL_DIR,
    "Negative 이미지": NEG_IMAGE_DIR,
    "기존 Validation 이미지": OLD_VAL_IMAGE_DIR,
    "기존 Validation 라벨": OLD_VAL_LABEL_DIR,
}

print("=" * 80)
print("경로 확인")
print("=" * 80)

for name, path in required_dirs.items():

    if not path.exists():
        raise FileNotFoundError(
            f"[오류] {name} 폴더가 없습니다.\n"
            f"{path}"
        )

    print(
        f"[OK] {name}\n"
        f"     {path}"
    )


# ============================================================
# 8. 기존 출력 폴더에 데이터가 있으면 경고
# ============================================================

existing_train_images = list(
    TRAIN_IMAGE_DIR.iterdir()
)

existing_train_labels = list(
    TRAIN_LABEL_DIR.iterdir()
)

if existing_train_images or existing_train_labels:

    print()
    print("=" * 80)
    print("[주의]")
    print("기존 finetune_detect 폴더 안에 파일이 존재합니다.")
    print("이번 실행에서는 같은 이름의 파일이 있으면 덮어쓸 수 있습니다.")
    print("=" * 80)


# ============================================================
# 9. Positive 이미지-라벨 짝 확인 및 복사
# ============================================================

positive_count = 0
missing_label_count = 0

print()
print("=" * 80)
print("Positive 데이터 복사")
print("=" * 80)

for image_path in sorted(
    POS_IMAGE_DIR.iterdir()
):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    label_path = (
        POS_LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    # --------------------------------------------
    # 라벨이 없는 Positive 이미지는 일단 제외
    # --------------------------------------------

    if not label_path.exists():

        print(
            f"[라벨 없음 - 제외] "
            f"{image_path.name}"
        )

        missing_label_count += 1
        continue

    # --------------------------------------------
    # 이미지 복사
    # --------------------------------------------

    target_image = (
        TRAIN_IMAGE_DIR
        / image_path.name
    )

    shutil.copy2(
        image_path,
        target_image
    )

    # --------------------------------------------
    # remapped 라벨 복사
    # --------------------------------------------

    target_label = (
        TRAIN_LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    shutil.copy2(
        label_path,
        target_label
    )

    positive_count += 1


# ============================================================
# 10. Negative 이미지 복사 + 빈 txt 생성
# ============================================================

negative_count = 0

print()
print("=" * 80)
print("Negative 데이터 복사")
print("=" * 80)

negative_images = []

for image_path in sorted(
    NEG_IMAGE_DIR.rglob("*")
):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    negative_images.append(
        image_path
    )


for index, image_path in enumerate(
    negative_images,
    start=1
):

    # --------------------------------------------
    # 파일명 충돌 방지를 위해 새 이름 부여
    # --------------------------------------------

    new_stem = (
        f"negative_0818_{index:04d}"
    )

    new_image_name = (
        new_stem
        + image_path.suffix.lower()
    )

    # --------------------------------------------
    # 이미지 복사
    # --------------------------------------------

    target_image = (
        TRAIN_IMAGE_DIR
        / new_image_name
    )

    shutil.copy2(
        image_path,
        target_image
    )

    # --------------------------------------------
    # Negative는 객체가 없으므로 빈 txt
    # --------------------------------------------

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
# 11. 클래스 번호 검사
#
# 최종 4-class 모델 기준:
#
# 0 = manhole
# 1 = pothole
# 2 = flood_area
# 3 = bollard
# ============================================================

print()
print("=" * 80)
print("클래스 번호 검사")
print("=" * 80)

class_counts = {
    0: 0,
    1: 0,
    2: 0,
    3: 0,
}

invalid_labels = []

for label_path in sorted(
    TRAIN_LABEL_DIR.glob("*.txt")
):

    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    # Negative 빈 txt
    if not text:
        continue

    for line_number, line in enumerate(
        text.splitlines(),
        start=1
    ):

        parts = line.strip().split()

        if len(parts) < 5:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    "YOLO Detection 형식 아님"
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
                    "class_id 숫자 변환 실패"
                )
            )

            continue

        if class_id not in class_counts:

            invalid_labels.append(
                (
                    label_path.name,
                    line_number,
                    f"잘못된 class_id={class_id}"
                )
            )

            continue

        class_counts[class_id] += 1


print(
    f"0 manhole    : {class_counts[0]}개"
)

print(
    f"1 pothole    : {class_counts[1]}개"
)

print(
    f"2 flood_area : {class_counts[2]}개"
)

print(
    f"3 bollard    : {class_counts[3]}개"
)


# ============================================================
# 12. 이미지-라벨 짝 최종 검사
# ============================================================

train_images = sorted(
    p
    for p in TRAIN_IMAGE_DIR.iterdir()
    if p.is_file()
    and p.suffix.lower()
    in IMAGE_EXTENSIONS
)

train_labels = sorted(
    TRAIN_LABEL_DIR.glob("*.txt")
)

missing_train_labels = []

for image_path in train_images:

    label_path = (
        TRAIN_LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    if not label_path.exists():

        missing_train_labels.append(
            image_path.name
        )


# ============================================================
# 13. 기존 Validation 데이터 수 확인
# ============================================================

old_val_images = [
    p
    for p in OLD_VAL_IMAGE_DIR.iterdir()
    if p.is_file()
    and p.suffix.lower()
    in IMAGE_EXTENSIONS
]

old_val_labels = list(
    OLD_VAL_LABEL_DIR.glob("*.txt")
)


# ============================================================
# 14. data.yaml 생성
#
# train = 새 8/18 데이터
# val   = 기존 4-class validation
# ============================================================

yaml_content = f"""train: {TRAIN_IMAGE_DIR.as_posix()}
val: {OLD_VAL_IMAGE_DIR.as_posix()}

nc: 4

names:
  0: manhole
  1: pothole
  2: flood_area
  3: bollard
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
# 15. README 성격의 summary 생성
# ============================================================

summary_text = f"""
YOLOv8m 4-class Fine-tuning Dataset
============================================================

[기존 모델]

D:/Hanium_Bike_AI/retry_crack/runs/detect/train_4class_no_crack/weights/best.pt


[클래스 기준]

0 = manhole
1 = pothole
2 = flood_area
3 = bollard


[새 Fine-tuning Train]

Positive:
{POS_IMAGE_DIR}

Positive Labels:
{POS_LABEL_DIR}

Negative:
{NEG_IMAGE_DIR}


[생성된 Train]

Images:
{TRAIN_IMAGE_DIR}

Labels:
{TRAIN_LABEL_DIR}

Positive 이미지 수:
{positive_count}

Negative 이미지 수:
{negative_count}

전체 Train 이미지 수:
{len(train_images)}

전체 Train Label 파일 수:
{len(train_labels)}


[Validation]

기존 4-class Validation을 그대로 사용

Images:
{OLD_VAL_IMAGE_DIR}

Labels:
{OLD_VAL_LABEL_DIR}

Validation 이미지 수:
{len(old_val_images)}

Validation Label 수:
{len(old_val_labels)}


[Class Instance Count]

0 manhole:
{class_counts[0]}

1 pothole:
{class_counts[1]}

2 flood_area:
{class_counts[2]}

3 bollard:
{class_counts[3]}


[data.yaml]

{yaml_path}


[중요]

- 기존 best.pt는 변경하지 않음
- 새 데이터는 전부 train으로 사용
- 기존 validation dataset은 그대로 유지
- Negative 이미지는 빈 txt 라벨 생성
- 새 Fine-tuning 결과는 별도 run 폴더에 저장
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
# 16. 최종 결과 출력
# ============================================================

print()
print("=" * 80)
print("YOLO Fine-tuning Dataset 생성 완료")
print("=" * 80)

print()
print("[새 TRAIN]")
print(
    f"Positive 이미지 : "
    f"{positive_count}장"
)

print(
    f"Negative 이미지 : "
    f"{negative_count}장"
)

print(
    f"전체 이미지     : "
    f"{len(train_images)}장"
)

print(
    f"전체 txt        : "
    f"{len(train_labels)}개"
)

print()

print("[기존 VAL]")
print(
    f"이미지 : "
    f"{len(old_val_images)}장"
)

print(
    f"라벨   : "
    f"{len(old_val_labels)}개"
)

print()

if missing_label_count > 0:

    print(
        f"[주의] Positive 이미지 중 "
        f"라벨이 없어서 제외된 이미지: "
        f"{missing_label_count}장"
    )

if missing_train_labels:

    print(
        f"[경고] Train 이미지 중 "
        f"txt가 없는 이미지: "
        f"{len(missing_train_labels)}장"
    )

if invalid_labels:

    print()
    print("[경고] 이상 라벨 발견")

    for item in invalid_labels[:20]:

        print(
            item
        )

else:

    print(
        "[OK] class_id 검사 정상"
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