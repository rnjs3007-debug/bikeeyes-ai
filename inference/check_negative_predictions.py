from __future__ import annotations

import csv
import gc
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path

import torch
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

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25

# GPU 0 사용
DEVICE = 0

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
    ".tif",
    ".tiff",
}


# ============================================================
# 2. 보조 함수
# ============================================================

def validate_paths() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다:\n{MODEL_PATH}"
        )

    for source_name, source_path in SOURCE_FOLDERS.items():
        if not source_path.is_dir():
            raise FileNotFoundError(
                f"{source_name} 폴더를 찾을 수 없습니다:\n"
                f"{source_path}"
            )


def collect_images(folder: Path) -> list[Path]:
    return sorted(
        path.resolve()
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def prepare_output_folders() -> None:
    for source_name in SOURCE_FOLDERS:
        for folder_name in [
            "detected_original",
            "detected_visualized",
            "labels",
        ]:
            (
                OUTPUT_ROOT
                / folder_name
                / source_name
            ).mkdir(
                parents=True,
                exist_ok=True,
            )


def make_unique_path(
    output_folder: Path,
    original_path: Path,
) -> Path:
    candidate = output_folder / original_path.name

    if not candidate.exists():
        return candidate

    count = 1

    while True:
        candidate = output_folder / (
            f"{original_path.stem}_{count}"
            f"{original_path.suffix}"
        )

        if not candidate.exists():
            return candidate

        count += 1


def clear_gpu_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 3. 메인 실행
# ============================================================

def main() -> None:
    validate_paths()
    prepare_output_folders()

    csv_path = OUTPUT_ROOT / "detection_results.csv"
    summary_path = OUTPUT_ROOT / "summary.txt"
    error_log_path = OUTPUT_ROOT / "error_log.txt"

    print("=" * 72)
    print("YOLOv8-seg negative 데이터 전체 검사 시작")
    print(f"모델: {MODEL_PATH}")
    print(f"imgsz: {IMAGE_SIZE}")
    print(f"conf: {CONFIDENCE_THRESHOLD}")
    print("처리 방식: 이미지 한 장씩")
    print("=" * 72)

    clear_gpu_memory()

    model = YOLO(str(MODEL_PATH))

    total_image_count = 0
    processed_image_count = 0
    detected_image_count = 0
    no_detection_count = 0
    error_count = 0

    source_total_counter: Counter[str] = Counter()
    source_detected_counter: Counter[str] = Counter()
    class_image_counter: Counter[int] = Counter()
    class_instance_counter: Counter[int] = Counter()

    csv_rows: list[dict[str, object]] = []
    error_lines: list[str] = []

    for source_name, source_folder in SOURCE_FOLDERS.items():

        image_paths = collect_images(source_folder)

        source_total_counter[source_name] = len(image_paths)
        total_image_count += len(image_paths)

        print()
        print("-" * 72)
        print(f"[{source_name}] 이미지 수: {len(image_paths)}")
        print(f"경로: {source_folder}")
        print("-" * 72)

        for local_index, original_path in enumerate(
            image_paths,
            start=1,
        ):
            processed_image_count += 1

            try:
                # 핵심:
                # 전체 목록이 아니라 이미지 한 장만 모델에 전달
                results = model.predict(
                    source=str(original_path),
                    imgsz=IMAGE_SIZE,
                    conf=CONFIDENCE_THRESHOLD,
                    device=DEVICE,
                    save=False,
                    save_txt=False,
                    verbose=False,
                )

                if not results:
                    no_detection_count += 1
                    continue

                result = results[0]

                if (
                    result.boxes is None
                    or len(result.boxes) == 0
                ):
                    no_detection_count += 1

                    if local_index % 100 == 0:
                        print(
                            f"[{source_name}] "
                            f"{local_index}/{len(image_paths)} 완료"
                        )

                    continue

                detected_classes = [
                    int(class_id)
                    for class_id
                    in result.boxes.cls.cpu().tolist()
                ]

                confidences = [
                    float(confidence)
                    for confidence
                    in result.boxes.conf.cpu().tolist()
                ]

                valid_indices = [
                    index
                    for index, class_id
                    in enumerate(detected_classes)
                    if class_id in CLASS_NAMES
                ]

                if not valid_indices:
                    no_detection_count += 1
                    continue

                detected_image_count += 1
                source_detected_counter[source_name] += 1

                unique_classes = sorted(
                    {
                        detected_classes[index]
                        for index in valid_indices
                    }
                )

                for class_id in unique_classes:
                    class_image_counter[class_id] += 1

                for index in valid_indices:
                    class_instance_counter[
                        detected_classes[index]
                    ] += 1

                # --------------------------------------------
                # 원본 이미지 복사
                # --------------------------------------------

                original_output_folder = (
                    OUTPUT_ROOT
                    / "detected_original"
                    / source_name
                )

                original_output_path = make_unique_path(
                    original_output_folder,
                    original_path,
                )

                shutil.copy2(
                    original_path,
                    original_output_path,
                )

                # --------------------------------------------
                # 시각화 이미지 저장
                # --------------------------------------------

                visualized_output_path = (
                    OUTPUT_ROOT
                    / "detected_visualized"
                    / source_name
                    / original_output_path.name
                )

                result.save(
                    filename=str(visualized_output_path)
                )

                # --------------------------------------------
                # 예측 polygon txt 저장
                # --------------------------------------------

                label_output_path = (
                    OUTPUT_ROOT
                    / "labels"
                    / source_name
                    / f"{original_output_path.stem}.txt"
                )

                result.save_txt(
                    txt_file=str(label_output_path),
                    save_conf=True,
                )

                # --------------------------------------------
                # CSV 기록
                # --------------------------------------------

                valid_confidences = [
                    confidences[index]
                    for index in valid_indices
                ]

                class_counts = Counter(
                    detected_classes[index]
                    for index in valid_indices
                )

                csv_rows.append(
                    {
                        "source_folder": source_name,
                        "filename": original_path.name,
                        "saved_filename": (
                            original_output_path.name
                        ),
                        "original_path": str(original_path),
                        "detected_classes": "|".join(
                            CLASS_NAMES[class_id]
                            for class_id in unique_classes
                        ),
                        "class_ids": "|".join(
                            str(class_id)
                            for class_id in unique_classes
                        ),
                        "instance_counts": "|".join(
                            (
                                f"{CLASS_NAMES[class_id]}:"
                                f"{class_counts[class_id]}"
                            )
                            for class_id in unique_classes
                        ),
                        "total_instances": len(valid_indices),
                        "max_confidence": round(
                            max(valid_confidences),
                            6,
                        ),
                        "mean_confidence": round(
                            sum(valid_confidences)
                            / len(valid_confidences),
                            6,
                        ),
                        "review_result": "",
                        "review_note": "",
                    }
                )

                print(
                    f"[검출 {detected_image_count}] "
                    f"{source_name} / "
                    f"{original_path.name} / "
                    f"{[CLASS_NAMES[c] for c in unique_classes]} / "
                    f"max conf={max(valid_confidences):.3f}"
                )

                # 현재 result 객체 참조 해제
                del result
                del results

                # 50장마다 캐시 정리
                if local_index % 50 == 0:
                    clear_gpu_memory()

            except torch.OutOfMemoryError as oom_error:
                error_count += 1

                message = (
                    f"[CUDA OOM] {original_path}\n"
                    f"{oom_error}\n"
                )

                print(message)
                error_lines.append(message)

                clear_gpu_memory()

            except Exception as image_error:
                error_count += 1

                message = (
                    f"[처리 오류] {original_path}\n"
                    f"{type(image_error).__name__}: "
                    f"{image_error}\n"
                )

                print(message)
                error_lines.append(message)

                clear_gpu_memory()

        clear_gpu_memory()

    # ========================================================
    # CSV 저장
    # ========================================================

    csv_fields = [
        "source_folder",
        "filename",
        "saved_filename",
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

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=csv_fields,
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    # ========================================================
    # 요약 txt 저장
    # ========================================================

    summary_lines = [
        "BikeEye YOLOv8-seg negative 데이터 검사 결과",
        "=" * 60,
        f"모델: {MODEL_PATH}",
        f"imgsz: {IMAGE_SIZE}",
        f"confidence threshold: {CONFIDENCE_THRESHOLD}",
        "",
        f"전체 이미지 수: {total_image_count}",
        f"처리 완료 이미지 수: {processed_image_count}",
        f"검출 발생 이미지 수: {detected_image_count}",
        f"검출 없음 이미지 수: {no_detection_count}",
        f"처리 오류 이미지 수: {error_count}",
        "",
    ]

    for source_name in SOURCE_FOLDERS:
        total = source_total_counter[source_name]
        detected = source_detected_counter[source_name]

        rate = (
            detected / total * 100
            if total > 0
            else 0.0
        )

        summary_lines.extend(
            [
                f"[{source_name}]",
                f"전체 이미지 수: {total}",
                f"검출 이미지 수: {detected}",
                f"검출 발생 비율: {rate:.2f}%",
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
            "검출 이미지는 모두 오탐이 아닙니다.",
            "실제 미세 크랙을 탐지한 이미지가 포함될 수 있습니다.",
        ]
    )

    summary_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8-sig",
    )

    if error_lines:
        error_log_path.write_text(
            "\n".join(error_lines),
            encoding="utf-8-sig",
        )

    print()
    print("=" * 72)
    print("검사 완료")
    print(f"전체 이미지: {total_image_count}")
    print(f"검출 이미지: {detected_image_count}")
    print(f"검출 없음: {no_detection_count}")
    print(f"처리 오류: {error_count}")
    print(f"결과 폴더: {OUTPUT_ROOT}")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("사용자가 실행을 중단했습니다.")
        sys.exit(1)

    except Exception as fatal_error:
        print()
        print("=" * 72)
        print("프로그램 실행 중 치명적인 오류가 발생했습니다.")
        print(
            f"{type(fatal_error).__name__}: "
            f"{fatal_error}"
        )
        print("=" * 72)

        traceback.print_exc()
        sys.exit(1)