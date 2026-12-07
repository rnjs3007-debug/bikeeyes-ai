"""
YOLOv8m-seg 노면파손(linear / alligator) 2단계 학습

왜 A+B를 한 번에 합치지 않았나:
- 합치면 간단하지만 수가 많은 공공데이터(A)에 모델이 끌려간다.
- 이 프로젝트에서 반복된 실패 원인이 "학습 데이터와 실제 주행 환경의 불일치"였기 때문에,
  마지막 학습 단계를 반드시 실촬영(B)으로 끝내는 순차 방식을 택했다.
- 대신 Fine-tuning을 너무 세게 하면 Base에서 배운 것을 잊으므로 lr을 낮게 둔다.

1단계 Base       : A(공공데이터, 관점 필터 + 검수 완료) 로 넓게 학습
2단계 Fine-tuning: B(테스트베드 실촬영) train/val 로 미세조정
3단계 최종 평가   : B test_holdout_raw_only (증강본 없는 실촬영 원본만, 학습에 쓰지 않음)

사용법:
    python train_seg_base_finetune.py base
    python train_seg_base_finetune.py finetune
    python train_seg_base_finetune.py eval
"""

import sys
from pathlib import Path

from ultralytics import YOLO

SEG_ROOT = Path(r"D:\Hanium_Bike_AI\segmentation_crack")
RUNS_DIR = SEG_ROOT / "runs"

DATA_A = SEG_ROOT / "source_A_only4_base_viewpoint_filtered_clean" / "data.yaml"
DATA_B = SEG_ROOT / "source_B_testbed_real_clean" / "data.yaml"

BASE_RUN_NAME = "base_train"
FINETUNE_RUN_NAME = "finetune_testbed_v3"

COMMON = dict(imgsz=640, batch=4, device=0, project=str(RUNS_DIR))

BASE_ARGS = dict(epochs=150, patience=30, **COMMON)

# v1: epochs=40, lr0=0.0001 -> holdout에서 conf를 올리면 precision/recall이 크게 흔들림(학습 부족 신호)
# v2/v3: B 미분류 재검수로 복원한 데이터 사용 + 학습 길이와 lr 조정 + copy_paste 증강
FINETUNE_ARGS = dict(epochs=100, lr0=0.0005, patience=30, copy_paste=0.3, **COMMON)


def train_base():
    model = YOLO("yolov8m-seg.pt")
    model.train(data=str(DATA_A), name=BASE_RUN_NAME, **BASE_ARGS)


def train_finetune():
    base_best = RUNS_DIR / BASE_RUN_NAME / "weights" / "best.pt"
    if not base_best.exists():
        raise FileNotFoundError(f"Base 모델이 없습니다. 먼저 base 학습을 실행하세요:\n{base_best}")
    model = YOLO(str(base_best))
    model.train(data=str(DATA_B), name=FINETUNE_RUN_NAME, **FINETUNE_ARGS)


def evaluate_holdout():
    best = RUNS_DIR / FINETUNE_RUN_NAME / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Fine-tuning 모델이 없습니다:\n{best}")
    model = YOLO(str(best))
    # data.yaml 의 test 는 test_holdout_raw_only 를 가리킨다 (step17 참고)
    metrics = model.val(data=str(DATA_B), split="test", imgsz=640, batch=4, device=0,
                        name=f"{FINETUNE_RUN_NAME}_holdout_eval", project=str(RUNS_DIR))

    print("\n===== test_holdout_raw_only 평가 =====")
    print(f"Box  mAP@0.5 : {metrics.box.map50:.3f}   mAP@0.5:0.95 : {metrics.box.map:.3f}")
    print(f"Mask mAP@0.5 : {metrics.seg.map50:.3f}   mAP@0.5:0.95 : {metrics.seg.map:.3f}")
    print(f"Mask P / R   : {metrics.seg.mp:.3f} / {metrics.seg.mr:.3f}")
    names = model.names
    for i, cls_id in enumerate(metrics.seg.ap_class_index):
        print(f"  {names[int(cls_id)]:10s} Mask AP@0.5 {metrics.seg.ap50[i]:.3f}  AP@0.5:0.95 {metrics.seg.ap[i]:.3f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "base":
        train_base()
    elif mode == "finetune":
        train_finetune()
    elif mode == "eval":
        evaluate_holdout()
    else:
        print(__doc__)
