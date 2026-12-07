
from pathlib import Path
import csv
import shutil
import gc

import torch
from ultralytics import YOLO


# ============================================================
# 1. 경로 설정
# ============================================================

SOURCE_DIR = Path(
    r"C:\Users\ai\Desktop\AR\260818\8.14(test_images)"
)

DETECT_MODEL_PATH = Path(
    r"D:\Hanium_Bike_AI\retry_crack\runs\detect"
    r"\train_4class_no_crack\weights\best.pt"
)

SEG_MODEL_PATH = Path(
    r"D:\Hanium_Bike_AI\segmentation_crack\runs"
    r"\finetune_testbed_v3-2\weights\best.pt"
)

OUTPUT_ROOT = Path(
    r"C:\Users\ai\Desktop\AR\260818\8.14(test_results)"
)


# ============================================================
# 2. 추론 설정
# ============================================================

IMGSZ = 640
CONF = 0.25
DEVICE = 0   # GPU 0 / CPU로 하려면 "cpu"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# 3. 출력 폴더
# ============================================================

DETECT_VIS_DIR = OUTPUT_ROOT / "yolo_detect" / "visualized"
DETECT_LABEL_DIR = OUTPUT_ROOT / "yolo_detect" / "labels"

SEG_VIS_DIR = OUTPUT_ROOT / "yolo_seg" / "visualized"
SEG_LABEL_DIR = OUTPUT_ROOT / "yolo_seg" / "labels"

ORIGINAL_DIR = OUTPUT_ROOT / "original"

SUMMARY_DIR = OUTPUT_ROOT / "summary"

for folder in [
    DETECT_VIS_DIR,
    DETECT_LABEL_DIR,
    SEG_VIS_DIR,
    SEG_LABEL_DIR,
    ORIGINAL_DIR,
    SUMMARY_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. 경로 검사
# ============================================================

if not SOURCE_DIR.exists():
    raise FileNotFoundError(
        f"테스트 이미지 폴더가 없습니다:\n{SOURCE_DIR}"
    )

if not DETECT_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLOv8m 모델이 없습니다:\n{DETECT_MODEL_PATH}"
    )

if not SEG_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Segmentation 모델이 없습니다:\n{SEG_MODEL_PATH}"
    )


# ============================================================
# 5. 이미지 수집
# ============================================================

image_paths = sorted(
    p
    for p in SOURCE_DIR.rglob("*")
    if p.is_file()
    and p.suffix.lower() in IMAGE_EXTENSIONS
)

print("=" * 80)
print("BikeEyes 테스트베드 이미지 2개 모델 통합 테스트")
print("=" * 80)
print(f"테스트 이미지 수: {len(image_paths)}")
print(f"원본 폴더: {SOURCE_DIR}")
print()
print(f"Detection 모델: {DETECT_MODEL_PATH}")
print(f"Segmentation 모델: {SEG_MODEL_PATH}")
print()
print(f"imgsz: {IMGSZ}")
print(f"conf: {CONF}")
print("=" * 80)

if len(image_paths) == 0:
    raise RuntimeError("테스트 이미지가 없습니다.")


# ============================================================
# 6. 모델 로드
# ============================================================

print("\n[1] YOLOv8m Detection 모델 로드 중...")
detect_model = YOLO(str(DETECT_MODEL_PATH))

print("Detection 클래스:")
print(detect_model.names)

print("\n[2] YOLOv8 Segmentation 모델 로드 중...")
seg_model = YOLO(str(SEG_MODEL_PATH))

print("Segmentation 클래스:")
print(seg_model.names)


# ============================================================
# 7. CSV 기록용
# ============================================================

detect_rows = []
seg_rows = []

detect_image_count = 0
seg_image_count = 0

detect_instance_count = 0
seg_instance_count = 0


# ============================================================
# 8. 이미지 한 장씩 처리
# ============================================================

for index, image_path in enumerate(image_paths, start=1):

    print()
    print(
        f"[{index}/{len(image_paths)}] "
        f"{image_path.name}"
    )

    # 원본 이미지 복사
    original_copy_path = ORIGINAL_DIR / image_path.name

    if not original_copy_path.exists():
        shutil.copy2(
            image_path,
            original_copy_path,
        )

    # ========================================================
    # A. YOLOv8m 객체탐지
    # ========================================================

    detect_results = detect_model.predict(
        source=str(image_path),
        imgsz=IMGSZ,
        conf=CONF,
        device=DEVICE,
        verbose=False,
        save=False,
    )

    detect_result = detect_results[0]

    if (
        detect_result.boxes is not None
        and len(detect_result.boxes) > 0
    ):

        detect_image_count += 1

        detect_classes = (
            detect_result.boxes.cls
            .cpu()
            .tolist()
        )

        detect_confidences = (
            detect_result.boxes.conf
            .cpu()
            .tolist()
        )

        detect_instance_count += len(detect_classes)

        # 시각화 결과 저장
        detect_visualized_path = (
            DETECT_VIS_DIR / image_path.name
        )

        detect_result.save(
            filename=str(detect_visualized_path)
        )

        # txt 저장
        detect_label_path = (
            DETECT_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        detect_result.save_txt(
            txt_file=str(detect_label_path),
            save_conf=True,
        )

        for class_id, confidence in zip(
            detect_classes,
            detect_confidences,
        ):
            class_id = int(class_id)

            detect_rows.append(
                {
                    "filename": image_path.name,
                    "class_id": class_id,
                    "class_name": (
                        detect_model.names[class_id]
                    ),
                    "confidence": round(
                        float(confidence),
                        6,
                    ),
                }
            )

        print(
            f"  Detection: "
            f"{len(detect_classes)}개 탐지"
        )

    else:
        print("  Detection: 없음")

    # ========================================================
    # B. YOLOv8 Segmentation
    # ========================================================

    seg_results = seg_model.predict(
        source=str(image_path),
        imgsz=IMGSZ,
        conf=CONF,
        device=DEVICE,
        verbose=False,
        save=False,
    )

    seg_result = seg_results[0]

    if (
        seg_result.boxes is not None
        and len(seg_result.boxes) > 0
    ):

        seg_image_count += 1

        seg_classes = (
            seg_result.boxes.cls
            .cpu()
            .tolist()
        )

        seg_confidences = (
            seg_result.boxes.conf
            .cpu()
            .tolist()
        )

        seg_instance_count += len(seg_classes)

        # 마스크 포함 시각화 저장
        seg_visualized_path = (
            SEG_VIS_DIR / image_path.name
        )

        seg_result.save(
            filename=str(seg_visualized_path)
        )

        # polygon txt 저장
        seg_label_path = (
            SEG_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        seg_result.save_txt(
            txt_file=str(seg_label_path),
            save_conf=True,
        )

        for class_id, confidence in zip(
            seg_classes,
            seg_confidences,
        ):
            class_id = int(class_id)

            seg_rows.append(
                {
                    "filename": image_path.name,
                    "class_id": class_id,
                    "class_name": (
                        seg_model.names[class_id]
                    ),
                    "confidence": round(
                        float(confidence),
                        6,
                    ),
                }
            )

        print(
            f"  Segmentation: "
            f"{len(seg_classes)}개 탐지"
        )

    else:
        print("  Segmentation: 없음")

    # GPU 메모리 정리
    del detect_results
    del detect_result
    del seg_results
    del seg_result

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 9. Detection CSV 저장
# ============================================================

detect_csv_path = (
    SUMMARY_DIR
    / "detection_results.csv"
)

with detect_csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "class_id",
            "class_name",
            "confidence",
        ],
    )

    writer.writeheader()
    writer.writerows(detect_rows)


# ============================================================
# 10. Segmentation CSV 저장
# ============================================================

seg_csv_path = (
    SUMMARY_DIR
    / "segmentation_results.csv"
)

with seg_csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "class_id",
            "class_name",
            "confidence",
        ],
    )

    writer.writeheader()
    writer.writerows(seg_rows)


# ============================================================
# 11. 전체 요약 저장
# ============================================================

summary_text = f"""
BikeEyes 테스트베드 2모델 통합 테스트 결과
============================================================

원본 이미지 폴더:
{SOURCE_DIR}

전체 테스트 이미지 수:
{len(image_paths)}

------------------------------------------------------------
[YOLOv8m Detection]

모델:
{DETECT_MODEL_PATH}

클래스:
{detect_model.names}

검출 발생 이미지 수:
{detect_image_count}

전체 검출 객체 수:
{detect_instance_count}

------------------------------------------------------------
[YOLOv8 Segmentation]

모델:
{SEG_MODEL_PATH}

클래스:
{seg_model.names}

검출 발생 이미지 수:
{seg_image_count}

전체 크랙 검출 수:
{seg_instance_count}

------------------------------------------------------------

공통 설정

imgsz:
{IMGSZ}

confidence:
{CONF}

============================================================
"""

summary_path = SUMMARY_DIR / "summary.txt"

summary_path.write_text(
    summary_text.strip(),
    encoding="utf-8-sig",
)


# ============================================================
# 12. 완료
# ============================================================

print()
print("=" * 80)
print("전체 테스트 완료")
print("=" * 80)

print(
    f"전체 이미지: "
    f"{len(image_paths)}장"
)

print(
    f"YOLOv8m 검출 발생 이미지: "
    f"{detect_image_count}장"
)

print(
    f"Segmentation 검출 발생 이미지: "
    f"{seg_image_count}장"
)

print()
print(f"결과 폴더:")
print(OUTPUT_ROOT)

print("=" * 80)