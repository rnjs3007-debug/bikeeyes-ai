"""
YOLOv8m 4클래스(manhole / pothole / flood_area / bollard) Detection 학습

5클래스 학습에서 crack 원천 데이터에 섞여 들어온 오염 라벨 때문에
pothole mAP50이 0.991 -> 0.0236 으로 무너졌고, 라벨만 지우고 이미지를 남긴 시도는
실제 객체가 배경으로 학습되면서 전 클래스를 무너뜨렸다.
그래서 crack이 포함된 이미지는 통째로 빼고 4클래스로 다시 구성했다
(데이터셋 생성: data_pipeline/build_finetune_5class_refactored.py, make_4class_datayaml.py).

균열(crack)은 별도 Segmentation 모델이 담당한다 (segmentation/ 참고).

사용법:
    python train_yolov8m_4class.py train      # 4클래스 기본 학습
    python train_yolov8m_4class.py finetune   # 실촬영 추가 데이터(Positive + Negative) 파인튜닝
    python train_yolov8m_4class.py val
"""

import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\Hanium_Bike_AI\retry_crack")
RUNS_DIR = ROOT / "runs" / "detect"

DATA_4CLASS = (ROOT / "data_real_bike_road" / "last_yolo_0704" / "use"
               / "finetune_4class_no_crack" / "data.yaml")
# 8/18 실촬영 추가 데이터: detection/finetune/260819_retry.py 가 생성
DATA_FINETUNE = Path(r"C:\Users\ai\Desktop\AR\260818\crack_finetune\detect\finetune_detect\data.yaml")

BASE_RUN = "train_4class_no_crack"
FINETUNE_RUN = "finetune_0819"


def train():
    model = YOLO("yolov8m.pt")
    model.train(data=str(DATA_4CLASS), imgsz=640, epochs=150, batch=4,
                optimizer="AdamW", lr0=0.001,
                device=0, project=str(RUNS_DIR), name=BASE_RUN)


def finetune():
    base_best = RUNS_DIR / BASE_RUN / "weights" / "best.pt"
    model = YOLO(str(base_best))
    # 새 데이터가 적어서(Positive 17장 + Negative 62장) 짧게, 낮은 lr로만 조정한다
    model.train(data=str(DATA_FINETUNE), imgsz=640, epochs=20, lr0=0.0005, batch=4,
                device=0, project=str(RUNS_DIR), name=FINETUNE_RUN)


def validate():
    best = RUNS_DIR / FINETUNE_RUN / "weights" / "best.pt"
    model = YOLO(str(best))
    metrics = model.val(data=str(DATA_4CLASS), split="val", imgsz=640, batch=4, device=0)
    print(f"mAP@0.5 {metrics.box.map50:.3f} / mAP@0.5:0.95 {metrics.box.map:.3f} "
          f"/ P {metrics.box.mp:.3f} / R {metrics.box.mr:.3f}")
    for i, cls_id in enumerate(metrics.box.ap_class_index):
        print(f"  {model.names[int(cls_id)]:10s} AP@0.5 {metrics.box.ap50[i]:.3f}  AP@0.5:0.95 {metrics.box.ap[i]:.3f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"train": train, "finetune": finetune, "val": validate}.get(mode, lambda: print(__doc__))()
