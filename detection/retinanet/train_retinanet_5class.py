from pathlib import Path
import csv
import time
import math
import random
import shutil

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from torchvision.transforms import functional as F
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models import ResNet50_Weights

try:
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    HAS_TORCHMETRICS = True
except Exception:
    HAS_TORCHMETRICS = False


# ============================================================
# RetinaNet 5CLASS 학습 코드
# ------------------------------------------------------------
# 데이터셋:
# D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final
#
# 데이터 구조:
# YOLO_640_5class_final/
# ├─ images/
# │  ├─ train/
# │  ├─ val/
# │  └─ test/
# ├─ labels/
# │  ├─ train/
# │  ├─ val/
# │  └─ test/
# └─ data.yaml
#
# YOLO txt 라벨:
# class_id x_center y_center width height
#
# 현재 YOLO 클래스:
# 0 manhole
# 1 pothole
# 2 flood_area
# 3 bollard
# 4 crack
#
# RetinaNet 내부 라벨:
# 0 = background
# 1 = manhole
# 2 = pothole
# 3 = flood_area
# 4 = bollard
# 5 = crack
#
# 따라서 num_classes = 실제 클래스 5개 + background 1개 = 6
# ============================================================


# ============================================================
# 1. 기본 경로 및 학습 설정
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

DATASET_DIR = BASE_DIR / "05_datasets" / "YOLO_640_5class_final"

# 소규모 테스트용 결과 폴더
OUTPUT_DIR = (
    BASE_DIR
    / "07_results"
    / "retinanet_train"
    / "retinanet_resnet50_fpn_5class_test"
)

CLASS_NAMES = [
    "manhole",
    "pothole",
    "flood_area",
    "bollard",
    "crack",
]

# background 포함
NUM_CLASSES = len(CLASS_NAMES) + 1

# ============================================================
# 2. 우선 테스트용 설정
# ------------------------------------------------------------
# 처음에는 아래 설정으로 실행하세요.
# 정상적으로 best.pth / last.pth 저장 확인 후,
# 본학습 시 아래 값을 수정하면 됩니다.
# ============================================================

EPOCHS = 1
BATCH_SIZE = 2
TRAIN_LIMIT = 3000
VAL_LIMIT = 1000

# ============================================================
# 본학습 시 추천 설정
# ------------------------------------------------------------
# 테스트 성공 후 아래처럼 바꾸세요.
#
# OUTPUT_DIR = (
#     BASE_DIR
#     / "07_results"
#     / "retinanet_train"
#     / "retinanet_resnet50_fpn_5class_e30"
# )
#
# EPOCHS = 30
# BATCH_SIZE = 2
# TRAIN_LIMIT = None
# VAL_LIMIT = 3000
#
# batch=4는 RTX 3060 12GB에서 OOM 가능성이 있으므로
# 먼저 batch=2로 안정성 확인 후 batch=4를 시도하세요.
# ============================================================

NUM_WORKERS = 0
LEARNING_RATE = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# AMP 사용: GPU 메모리 절약 및 속도 개선
USE_AMP = True

# 중간 저장 간격
# 1 epoch가 길기 때문에 중간에도 latest_step.pth를 저장합니다.
SAVE_EVERY_N_BATCHES = 2000

# True면 기존 테스트 결과 폴더 삭제 후 새로 시작
# 본학습 resume을 할 계획이면 False로 두세요.
CLEAR_OUTPUT = True

# resume 사용 여부
# 처음 테스트할 때는 None
# 이어서 학습할 때는 last.pth 경로를 넣을 수 있습니다.
RESUME_FROM = None
# 예:
# RESUME_FROM = r"D:\Hanium_Bike_AI\07_results\retinanet_train\retinanet_resnet50_fpn_5class_e30\weights\last.pth"


# ============================================================
# 3. 유틸 함수
# ============================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 재현성 우선 설정
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collect_images(image_dir: Path):
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    files = []
    for ext in exts:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(set(files))


def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    """
    YOLO normalized xywh 좌표를 RetinaNet용 pixel xyxy 좌표로 변환
    """
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h

    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))

    return x1, y1, x2, y2


def collate_fn(batch):
    """
    Torchvision detection 모델은 이미지/타겟을 list 형태로 받기 때문에
    DataLoader에서 collate_fn이 필요합니다.
    """
    images, targets = zip(*batch)
    return list(images), list(targets)


def prepare_output_dir():
    if CLEAR_OUTPUT and RESUME_FROM is None and OUTPUT_DIR.exists():
        print(f"[안내] 기존 출력 폴더 삭제: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "weights").mkdir(parents=True, exist_ok=True)


def save_checkpoint(model, optimizer, scaler, epoch, best_map50, path: Path, completed_epoch: int):
    """
    체크포인트 저장
    completed_epoch:
      - epoch가 완전히 끝난 경우: 해당 epoch 번호
      - epoch 중간 저장인 경우: epoch - 1
    """
    checkpoint = {
        "epoch": epoch,
        "completed_epoch": completed_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_map50": best_map50,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "dataset_dir": str(DATASET_DIR),
    }

    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    torch.save(checkpoint, path)


def load_checkpoint(model, optimizer, scaler, checkpoint_path: str):
    ckpt_path = Path(checkpoint_path)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"resume checkpoint가 없습니다: {ckpt_path}")

    print(f"[RESUME] 체크포인트 로드: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    completed_epoch = int(checkpoint.get("completed_epoch", checkpoint.get("epoch", 0)))
    best_map50 = float(checkpoint.get("best_map50", -1.0))

    start_epoch = completed_epoch + 1

    print(f"[RESUME] 완료된 epoch: {completed_epoch}")
    print(f"[RESUME] 다음 시작 epoch: {start_epoch}")
    print(f"[RESUME] best_map50: {best_map50}")

    return start_epoch, best_map50


# ============================================================
# 4. YOLO txt Dataset
# ============================================================

class YoloTxtDetectionDataset(Dataset):
    """
    YOLO txt 라벨을 읽어서 Torchvision RetinaNet 학습용 target dict로 변환합니다.

    YOLO txt:
      class_id x_center y_center width height

    반환 target:
      {
        "boxes": Tensor[N, 4]  # xyxy pixel 좌표
        "labels": Tensor[N]   # RetinaNet label, 1~5
        "image_id": Tensor[1]
        "area": Tensor[N]
        "iscrowd": Tensor[N]
      }
    """

    def __init__(self, dataset_dir: Path, split: str, limit=None):
        self.dataset_dir = dataset_dir
        self.split = split

        self.image_dir = dataset_dir / "images" / split
        self.label_dir = dataset_dir / "labels" / split

        if not self.image_dir.exists():
            raise FileNotFoundError(f"이미지 폴더 없음: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(f"라벨 폴더 없음: {self.label_dir}")

        image_files = collect_images(self.image_dir)

        valid_files = []
        skipped_no_label = 0
        skipped_empty_label = 0

        for img_path in image_files:
            label_path = self.label_dir / f"{img_path.stem}.txt"

            if not label_path.exists():
                skipped_no_label += 1
                continue

            if label_path.stat().st_size == 0:
                skipped_empty_label += 1
                continue

            valid_files.append(img_path)

        if limit is not None:
            valid_files = valid_files[:limit]

        self.image_files = valid_files

        print(f"[{split}] 이미지 수: {len(self.image_files)}")
        print(f"[{split}] 라벨 없음 건너뜀: {skipped_no_label}")
        print(f"[{split}] 빈 라벨 건너뜀: {skipped_empty_label}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size

        boxes = []
        labels = []

        with open(label_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"라벨 형식 오류: {label_path}, line {line_num}: {line}"
                    )

                yolo_cls = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:])

                if yolo_cls < 0 or yolo_cls >= len(CLASS_NAMES):
                    raise ValueError(
                        f"클래스 번호 오류: {label_path}, class={yolo_cls}"
                    )

                x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])

                # RetinaNet에서 0은 background이므로 YOLO class id에 +1
                labels.append(yolo_cls + 1)

        if len(boxes) == 0:
            raise ValueError(f"유효한 bbox가 없는 라벨: {label_path}")

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        image_id = torch.tensor([idx], dtype=torch.int64)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
        }

        image_tensor = F.to_tensor(image)

        return image_tensor, target


# ============================================================
# 5. RetinaNet 모델 정의
# ============================================================

def build_model():
    """
    RetinaNet ResNet50 FPN 모델 생성.

    weights=None:
      COCO detection head는 사용하지 않습니다.
      우리가 num_classes=6으로 새 head를 구성합니다.

    weights_backbone=ResNet50_Weights.DEFAULT:
      backbone은 ImageNet 사전학습 가중치를 사용합니다.
    """
    model = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=NUM_CLASSES,
        trainable_backbone_layers=5,
    )

    return model


# ============================================================
# 6. 학습 함수
# ============================================================

def train_one_epoch(model, dataloader, optimizer, scaler, epoch):
    model.train()

    total_loss = 0.0
    total_batches = 0

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", ncols=120)

    for batch_idx, (images, targets) in enumerate(pbar, start=1):
        images = [img.to(DEVICE) for img in images]
        targets = [
            {k: v.to(DEVICE) for k, v in target.items()}
            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        if USE_AMP and DEVICE == "cuda":
            with torch.amp.autocast(device_type="cuda", enabled=True):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()

        else:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()

        loss_value = float(losses.detach().cpu())

        if not math.isfinite(loss_value):
            raise RuntimeError(f"비정상 loss 발생: {loss_value}")

        total_loss += loss_value
        total_batches += 1

        avg_loss = total_loss / total_batches

        pbar.set_postfix({
            "loss": f"{loss_value:.4f}",
            "avg": f"{avg_loss:.4f}",
        })

        # 긴 epoch 도중 컴퓨터가 꺼지는 경우를 대비한 중간 저장
        if SAVE_EVERY_N_BATCHES and batch_idx % SAVE_EVERY_N_BATCHES == 0:
            step_path = OUTPUT_DIR / "weights" / "latest_step.pth"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_map50=-1.0,
                path=step_path,
                completed_epoch=epoch - 1,
            )
            print(f"\n[중간 저장] {step_path} / epoch={epoch}, batch={batch_idx}")

    avg_loss = total_loss / max(total_batches, 1)
    return avg_loss


# ============================================================
# 7. mAP 평가 함수
# ============================================================

@torch.no_grad()
def evaluate_map(model, dataloader, epoch):
    if not HAS_TORCHMETRICS:
        print("[경고] torchmetrics가 설치되지 않아 mAP 평가를 건너뜁니다.")
        print("설치 명령어: pip install torchmetrics pycocotools")
        return {
            "map": -1.0,
            "map50": -1.0,
            "map75": -1.0,
        }

    model.eval()

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
    )

    pbar = tqdm(dataloader, desc=f"Val Epoch {epoch}", ncols=120)

    for images, targets in pbar:
        images = [img.to(DEVICE) for img in images]

        outputs = model(images)

        outputs_cpu = []
        targets_cpu = []

        for output in outputs:
            outputs_cpu.append({
                "boxes": output["boxes"].detach().cpu(),
                "scores": output["scores"].detach().cpu(),
                "labels": output["labels"].detach().cpu(),
            })

        for target in targets:
            targets_cpu.append({
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
            })

        metric.update(outputs_cpu, targets_cpu)

    result = metric.compute()

    map_value = float(result["map"])
    map50_value = float(result["map_50"])
    map75_value = float(result["map_75"])

    print()
    print(f"[Val Epoch {epoch}] mAP50-95: {map_value:.4f}")
    print(f"[Val Epoch {epoch}] mAP50   : {map50_value:.4f}")
    print(f"[Val Epoch {epoch}] mAP75   : {map75_value:.4f}")

    return {
        "map": map_value,
        "map50": map50_value,
        "map75": map75_value,
    }


# ============================================================
# 8. Main
# ============================================================

def main():
    set_seed(SEED)
    prepare_output_dir()

    print("=" * 80)
    print("RetinaNet 5CLASS 학습 시작")
    print("=" * 80)
    print(f"DATASET_DIR : {DATASET_DIR}")
    print(f"OUTPUT_DIR  : {OUTPUT_DIR}")
    print(f"DEVICE      : {DEVICE}")
    print(f"NUM_CLASSES : {NUM_CLASSES}  # background 포함")
    print(f"CLASS_NAMES : {CLASS_NAMES}")
    print(f"EPOCHS      : {EPOCHS}")
    print(f"BATCH_SIZE  : {BATCH_SIZE}")
    print(f"TRAIN_LIMIT : {TRAIN_LIMIT}")
    print(f"VAL_LIMIT   : {VAL_LIMIT}")
    print(f"LR          : {LEARNING_RATE}")
    print(f"MOMENTUM    : {MOMENTUM}")
    print(f"WEIGHT_DECAY: {WEIGHT_DECAY}")
    print("=" * 80)

    if DEVICE != "cuda":
        print("[경고] CUDA GPU가 감지되지 않았습니다. CPU 학습은 매우 느립니다.")

    train_dataset = YoloTxtDetectionDataset(
        dataset_dir=DATASET_DIR,
        split="train",
        limit=TRAIN_LIMIT,
    )

    val_dataset = YoloTxtDetectionDataset(
        dataset_dir=DATASET_DIR,
        split="val",
        limit=VAL_LIMIT,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    model = build_model()
    model.to(DEVICE)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.amp.GradScaler(
        device="cuda",
        enabled=(USE_AMP and DEVICE == "cuda"),
    )

    results_csv = OUTPUT_DIR / "results.csv"

    start_epoch = 1
    best_map50 = -1.0

    if RESUME_FROM is not None:
        start_epoch, best_map50 = load_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            checkpoint_path=RESUME_FROM,
        )
    else:
        with open(results_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "time_sec",
                "train_loss",
                "val_map50_95",
                "val_map50",
                "val_map75",
                "lr",
            ])

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
        )

        val_result = evaluate_map(
            model=model,
            dataloader=val_loader,
            epoch=epoch,
        )

        elapsed = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        # epoch 종료 후 last 저장
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            best_map50=best_map50,
            path=OUTPUT_DIR / "weights" / "last.pth",
            completed_epoch=epoch,
        )

        # best 저장 기준: mAP50
        if val_result["map50"] > best_map50:
            best_map50 = val_result["map50"]

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_map50=best_map50,
                path=OUTPUT_DIR / "weights" / "best.pth",
                completed_epoch=epoch,
            )

            print(f"[저장] best.pth 갱신: epoch={epoch}, mAP50={best_map50:.4f}")

        with open(results_csv, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{elapsed:.2f}",
                f"{train_loss:.6f}",
                f"{val_result['map']:.6f}",
                f"{val_result['map50']:.6f}",
                f"{val_result['map75']:.6f}",
                f"{current_lr:.8f}",
            ])

        print()
        print("-" * 80)
        print(f"Epoch {epoch}/{EPOCHS} 완료")
        print(f"소요 시간: {elapsed / 60:.2f}분")
        print(f"train_loss: {train_loss:.6f}")
        print(f"val_mAP50-95: {val_result['map']:.6f}")
        print(f"val_mAP50: {val_result['map50']:.6f}")
        print(f"val_mAP75: {val_result['map75']:.6f}")
        print(f"best_mAP50: {best_map50:.6f}")
        print("-" * 80)

    print()
    print("=" * 80)
    print("RetinaNet 5CLASS 학습 완료")
    print("=" * 80)
    print(f"결과 폴더: {OUTPUT_DIR}")
    print(f"best model: {OUTPUT_DIR / 'weights' / 'best.pth'}")
    print(f"last model: {OUTPUT_DIR / 'weights' / 'last.pth'}")
    print(f"results.csv: {results_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()