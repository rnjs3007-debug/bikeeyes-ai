from __future__ import annotations

import csv
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


# ============================================================
# 1. 사용자 설정
# ============================================================

MODEL_PATH = Path(
    r"D:\Hanium_Bike_AI\segmentation_crack"
    r"\runs\finetune_testbed_v3-2\weights\best.pt"
)

SOURCE_FOLDERS = {
    "negative_1": Path(
        r"D:\Hanium_Bike_AI\retry_crack"
        r"\data_real_bike_road\negative_1\images"
    ),
    "negative_2": Path(
        r"D:\Hanium_Bike_AI\retry_crack"
        r"\data_real_bike_road\negative_2\images"
    ),
}

OUTPUT_ROOT = Path(
    r"D:\Hanium_Bike_AI\segmentation_crack\negative_full_check"
)

# 현재 기존 평가와 같은 조건
IMAGE_SIZE = 640
CONFIDENCE = 0.25

# 사용자 모델 클래스
CLASS_NAMES = {
    0: "linear",
    1: "alligator",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# 2. 기본 검사
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다:\n{MODEL_PATH}")

for source_name, source_path in SOURCE_FOLDERS.items():
    if not source_path.exists():
        raise FileNotFoundError(
            f"{source_name} 이미지 폴더를 찾을 수 없습니다:\n{source_path}"
        )


# ============================================================
# 3. 출력 폴더 준비
# ============================================================

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_ROOT / "detection_results.csv"
SUMMARY_PATH = OUTPUT_ROOT / "summary.txt"

for source_name in SOURCE_FOLDERS:
    (OUTPUT_ROOT / "detected_original" / source_name).mkdir(
        parents=True,
        exist_ok=True,
    )
    (OUTPUT_ROOT / "detected_visualized" / source_name).mkdir(
        parents=True,
        exist_ok=True,
    )
    (OUTPUT_ROOT / "labels" / source_name).mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 4. 모델 불러오기
# ============================================================

print("=" * 70)
print("YOLOv8-seg negative 데이터 전체 검사 시작")
print(f"모델: {MODEL_PATH}")
print(f"imgsz: {IMAGE_SIZE}")
print(f"conf: {CONFIDENCE}")
print("=" * 70)

model = YOLO(str(MODEL_PATH))


# ============================================================
# 5. 결과 집계 변수
# ============================================================

total_image_count = 0
detected_image_count = 0
no_detection_count = 0

source_total_counter: Counter[str] = Counter()
source_detected_counter: Counter[str] = Counter()
class_image_counter: Counter[int] = Counter()
class_instance_counter: Counter[int] = Counter()

csv_rows: list[dict[str, str | int | float]] = []


# ============================================================
# 6. 폴더별 예측
# ============================================================

for source_name, source_path in SOURCE_FOLDERS.items():

    image_paths = sorted(
        path
        for path in source_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    source_total_counter[source_name] = len(image_paths)
    total_image_count += len(image_paths)

    print()
    print("-" * 70)
    print(f"[{source_name}] 이미지 수: {len(image_paths)}")
    print(f"경로: {source_path}")
    print("-" * 70)

    if not image_paths:
        print(f"경고: {source_name}에서 이미지가 발견되지 않았습니다.")
        continue

    # stream=True를 사용하면 약 1,200장을 한꺼번에 메모리에 쌓지 않고
    # 한 장씩 결과를 처리합니다.
    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        save=False,
        verbose=False,
        stream=True,
    )

    for index, result in enumerate(results, start=1):

        original_path = Path(result.path)

        if result.boxes is None or len(result.boxes) == 0:
            no_detection_count += 1

            if index % 100 == 0:
                print(
                    f"[{source_name}] {index}/{len(image_paths)} 처리 완료"
                )
            continue

        # 검출 결과의 클래스와 confidence
        detected_classes = [
            int(value)
            for value in result.boxes.cls.cpu().tolist()
        ]
        confidences = [
            float(value)
            for value in result.boxes.conf.cpu().tolist()
        ]

        # class 0 또는 class 1만 검사
        valid_indices = [
            i
            for i, class_id in enumerate(detected_classes)
            if class_id in CLASS_NAMES
        ]

        if not valid_indices:
            no_detection_count += 1
            continue

        detected_image_count += 1
        source_detected_counter[source_name] += 1

        unique_classes = sorted(
            {detected_classes[i] for i in valid_indices}
        )

        for class_id in unique_classes:
            class_image_counter[class_id] += 1

        for i in valid_indices:
            class_instance_counter[detected_classes[i]] += 1

        # ----------------------------------------------------
        # A. 원본 이미지 복사
        # ----------------------------------------------------

        original_output_path = (
            OUTPUT_ROOT
            / "detected_original"
            / source_name
            / original_path.name
        )

        shutil.copy2(
            original_path,
            original_output_path,
        )

        # ----------------------------------------------------
        # B. 예측 마스크가 표시된 이미지 저장
        # ----------------------------------------------------

        visualized_output_path = (
            OUTPUT_ROOT
            / "detected_visualized"
            / source_name
            / original_path.name
        )

        # result.save()는 모델 예측 마스크와 클래스 이름이 표시된
        # 이미지를 저장합니다.
        result.save(filename=str(visualized_output_path))

        # ----------------------------------------------------
        # C. 예측 segmentation txt 저장
        # ----------------------------------------------------

        label_output_path = (
            OUTPUT_ROOT
            / "labels"
            / source_name
            / f"{original_path.stem}.txt"
        )

        result.save_txt(
            txt_file=str(label_output_path),
            save_conf=True,
        )

        # ----------------------------------------------------
        # D. CSV 기록
        # ----------------------------------------------------

        class_names_in_image = [
            CLASS_NAMES[class_id]
            for class_id in unique_classes
        ]

        class_instance_counts = {
            CLASS_NAMES[class_id]: detected_classes.count(class_id)
            for class_id in unique_classes
        }

        maximum_confidence = max(
            confidences[i]
            for i in valid_indices
        )

        mean_confidence = sum(
            confidences[i]
            for i in valid_indices
        ) / len(valid_indices)

        csv_rows.append(
            {
                "source_folder": source_name,
                "filename": original_path.name,
                "original_path": str(original_path),
                "detected_classes": "|".join(class_names_in_image),
                "class_ids": "|".join(
                    str(class_id)
                    for class_id in unique_classes
                ),
                "instance_counts": "|".join(
                    f"{name}:{count}"
                    for name, count in class_instance_counts.items()
                ),
                "total_instances": len(valid_indices),
                "max_confidence": round(maximum_confidence, 6),
                "mean_confidence": round(mean_confidence, 6),
                "review_result": "",
                "review_note": "",
            }
        )

        print(
            f"[검출 {detected_image_count}] "
            f"{source_name} / {original_path.name} / "
            f"{class_names_in_image} / "
            f"최대 conf={maximum_confidence:.3f}"
        )


# ============================================================
# 7. CSV 저장
# ============================================================

CSV_FIELDS = [
    "source_folder",
    "filename",
    "original_path",
    "detected_classes",
    "class_ids",
    "instance_counts",
    "total_instances",
    "max_confidence",
    "mean_confidence",
    "review_result",
    "review_note",
]

with CSV_PATH.open(
    mode="w",
    encoding="utf-8-sig",
    newline="",
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=CSV_FIELDS,
    )
    writer.writeheader()
    writer.writerows(csv_rows)


# ============================================================
# 8. 요약 txt 저장
# ============================================================

summary_lines = [
    "BikeEye YOLOv8-seg negative 데이터 검사 결과",
    "=" * 60,
    f"모델: {MODEL_PATH}",
    f"imgsz: {IMAGE_SIZE}",
    f"confidence threshold: {CONFIDENCE}",
    "",
    f"전체 이미지 수: {total_image_count}",
    f"검출 발생 이미지 수: {detected_image_count}",
    f"검출 없음 이미지 수: {no_detection_count}",
    "",
]

for source_name in SOURCE_FOLDERS:
    total = source_total_counter[source_name]
    detected = source_detected_counter[source_name]

    detection_rate = (
        detected / total * 100
        if total > 0
        else 0.0
    )

    summary_lines.extend(
        [
            f"[{source_name}]",
            f"전체 이미지: {total}",
            f"검출 이미지: {detected}",
            f"검출 발생 비율: {detection_rate:.2f}%",
            "",
        ]
    )

summary_lines.extend(
    [
        "[클래스별 검출 이미지 수]",
        f"linear(class 0): {class_image_counter[0]}",
        f"alligator(class 1): {class_image_counter[1]}",
        "",
        "[클래스별 전체 인스턴스 수]",
        f"linear(class 0): {class_instance_counter[0]}",
        f"alligator(class 1): {class_instance_counter[1]}",
        "",
        "주의:",
        "검출 발생 이미지가 모두 오탐이라는 의미는 아닙니다.",
        "실제 미세 크랙을 올바르게 탐지한 이미지가 포함될 수 있습니다.",
        "detected_visualized 폴더를 사람이 확인하여",
        "정탐 / 오탐 / 애매로 분류해야 합니다.",
    ]
)

SUMMARY_PATH.write_text(
    "\n".join(summary_lines),
    encoding="utf-8-sig",
)


# ============================================================
# 9. 완료 출력
# ============================================================

print()
print("=" * 70)
print("검사 완료")
print(f"전체 이미지 수: {total_image_count}")
print(f"검출 발생 이미지 수: {detected_image_count}")
print(f"검출 없음 이미지 수: {no_detection_count}")
print(f"CSV: {CSV_PATH}")
print(f"요약: {SUMMARY_PATH}")
print(f"결과 루트: {OUTPUT_ROOT}")
print("=" * 70)