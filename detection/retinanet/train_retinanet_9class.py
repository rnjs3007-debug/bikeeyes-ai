from pathlib import Path
import csv
import time
import math
import random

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
# RetinaNet 9CLASS 학습 코드
# ------------------------------------------------------------
# 입력 데이터셋:
# D:\Hanium_Bike_AI\05_datasets\YOLO_640_9CLASS
#
# YOLO 라벨:
# class x_center y_center width height
#
# RetinaNet 내부 라벨:
# 0 = background
# 1~9 = 실제 클래스
#
# YOLO class 0~8 -> RetinaNet label 1~9 로 변환
# ============================================================


# ============================================================
# 1. 기본 설정
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

DATASET_DIR = BASE_DIR / "05_datasets" / "YOLO_640_9CLASS"

OUTPUT_DIR = (
    BASE_DIR
    / "07_results"
    / "retinanet_train"
    / "retinanet_resnet50_fpn_9class_e30"
)

CLASS_NAMES = [
    "manhole",          # YOLO 0 -> RetinaNet 1
    "pothole",          # YOLO 1 -> RetinaNet 2
    "flood_area",       # YOLO 2 -> RetinaNet 3
    "box",              # YOLO 3 -> RetinaNet 4
    "water_container",  # YOLO 4 -> RetinaNet 5
    "kickboard",        # YOLO 5 -> RetinaNet 6
    "trash_pile",       # YOLO 6 -> RetinaNet 7
    "crack",            # YOLO 7 -> RetinaNet 8
    "bollard",          # YOLO 8 -> RetinaNet 9
]

# 실제 클래스 9개 + background 1개
NUM_CLASSES = len(CLASS_NAMES) + 1

EPOCHS = 30

# RTX 3060 12GB 기준
# OOM 나면 1로 낮추세요.
BATCH_SIZE = 2

NUM_WORKERS = 0
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# AMP 사용: 메모리 절약 및 속도 개선
USE_AMP = True

# 너무 큰 val 전체 평가가 오래 걸리면 제한 가능
# 최종 비교를 정확히 하려면 None 권장
# 빠른 중간 확인용이면 3000 또는 5000 사용 가능
VAL_LIMIT = 3000

# 데이터 일부만 테스트하고 싶을 때 사용
# 전체 학습은 None
TRAIN_LIMIT = None

SEED = 42


# ============================================================
# 2. 유틸 함수
# ============================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_images(image_dir: Path):
    exts = [".jpg", ".jpeg", ".png"]
    files = []
    for ext in exts:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(set(files))


def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    """
    YOLO normalized bbox -> pixel xyxy
    """
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h

    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))

    return x1, y1, x2, y2


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def make_output_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "weights").mkdir(parents=True, exist_ok=True)


def save_checkpoint(model, optimizer, epoch, best_map50, path: Path):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_map50": best_map50,
            "class_names": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
        },
        path,
    )


# ============================================================
# 3. Dataset
# ============================================================

class YoloTxtDetectionDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str, limit=None):
        self.dataset_dir = dataset_dir
        self.split = split

        self.image_dir = dataset_dir / "images" / split
        self.label_dir = dataset_dir / "labels" / split

        if not self.image_dir.exists():
            raise FileNotFoundError(f"이미지 폴더 없음: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(f"라벨 폴더 없음: {self.label_dir}")

        self.image_files = collect_images(self.image_dir)

        valid_files = []
        skipped_no_label = 0
        skipped_empty = 0

        for img_path in self.image_files:
            label_path = self.label_dir / f"{img_path.stem}.txt"

            if not label_path.exists():
                skipped_no_label += 1
                continue

            if label_path.stat().st_size == 0:
                skipped_empty += 1
                continue

            valid_files.append(img_path)

        self.image_files = valid_files

        if limit is not None:
            self.image_files = self.image_files[:limit]

        print(f"[{split}] 이미지 수: {len(self.image_files)}")
        print(f"[{split}] 라벨 없음 건너뜀: {skipped_no_label}")
        print(f"[{split}] 빈 라벨 건너뜀: {skipped_empty}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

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

                # 너무 작은 박스 또는 비정상 박스 제외
                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])

                # RetinaNet: 0은 background, 실제 클래스는 1부터
                labels.append(yolo_cls + 1)

        if len(boxes) == 0:
            # RetinaNet 학습 안정성을 위해 빈 타겟 방지
            # 이 경우 아주 작은 dummy box를 넣는 대신 오류 처리
            raise ValueError(f"유효한 bbox가 없는 라벨: {label_path}")

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        image_id = torch.tensor([idx])
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
        }

        img_tensor = F.to_tensor(img)

        return img_tensor, target


# ============================================================
# 4. Model
# ============================================================

def build_model():
    """
    RetinaNet ResNet50 FPN 모델 생성.
    weights=None: COCO detection head는 사용하지 않음.
    weights_backbone=ResNet50_Weights.DEFAULT: ImageNet pretrained backbone 사용.
    """
    model = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=NUM_CLASSES,
        trainable_backbone_layers=5,
    )
    return model


# ============================================================
# 5. Train / Evaluate
# ============================================================

def train_one_epoch(model, dataloader, optimizer, scaler, epoch):
    model.train()

    total_loss = 0.0
    total_batches = 0

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", ncols=120)

    for images, targets in pbar:
        images = [img.to(DEVICE) for img in images]
        targets = [
            {k: v.to(DEVICE) for k, v in t.items()}
            for t in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        if USE_AMP and DEVICE == "cuda":
            with torch.cuda.amp.autocast():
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

        pbar.set_postfix({
            "loss": f"{loss_value:.4f}",
            "avg": f"{total_loss / total_batches:.4f}",
        })

    avg_loss = total_loss / max(total_batches, 1)
    return avg_loss


@torch.no_grad()
def evaluate_map(model, dataloader, epoch):
    if not HAS_TORCHMETRICS:
        print("[경고] torchmetrics가 없어 mAP 평가를 건너뜁니다.")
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

        for out in outputs:
            outputs_cpu.append({
                "boxes": out["boxes"].detach().cpu(),
                "scores": out["scores"].detach().cpu(),
                "labels": out["labels"].detach().cpu(),
            })

        for t in targets:
            targets_cpu.append({
                "boxes": t["boxes"].detach().cpu(),
                "labels": t["labels"].detach().cpu(),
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
# 6. Main
# ============================================================

def main():
    set_seed(SEED)
    make_output_dirs()

    print("=" * 80)
    print("RetinaNet 9CLASS 학습 시작")
    print("=" * 80)
    print(f"DATASET_DIR: {DATASET_DIR}")
    print(f"OUTPUT_DIR : {OUTPUT_DIR}")
    print(f"DEVICE     : {DEVICE}")
    print(f"NUM_CLASSES: {NUM_CLASSES}  # background 포함")
    print(f"EPOCHS     : {EPOCHS}")
    print(f"BATCH_SIZE : {BATCH_SIZE}")
    print(f"TRAIN_LIMIT: {TRAIN_LIMIT}")
    print(f"VAL_LIMIT  : {VAL_LIMIT}")
    print("=" * 80)

    if DEVICE != "cuda":
        print("[경고] CUDA GPU가 감지되지 않았습니다. CPU 학습은 매우 느립니다.")

    train_dataset = YoloTxtDetectionDataset(
        DATASET_DIR,
        split="train",
        limit=TRAIN_LIMIT,
    )

    val_dataset = YoloTxtDetectionDataset(
        DATASET_DIR,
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

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and DEVICE == "cuda"))

    results_csv = OUTPUT_DIR / "results.csv"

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

    best_map50 = -1.0

    for epoch in range(1, EPOCHS + 1):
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

        map50 = val_result["map50"]

        # last 저장
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_map50=best_map50,
            path=OUTPUT_DIR / "weights" / "last.pth",
        )

        # best 저장
        if map50 > best_map50:
            best_map50 = map50
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_map50=best_map50,
                path=OUTPUT_DIR / "weights" / "best.pth",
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
        print(f"best_mAP50: {best_map50:.6f}")
        print("-" * 80)

    print()
    print("=" * 80)
    print("RetinaNet 9CLASS 학습 완료")
    print("=" * 80)
    print(f"결과 폴더: {OUTPUT_DIR}")
    print(f"best model: {OUTPUT_DIR / 'weights' / 'best.pth'}")
    print(f"last model: {OUTPUT_DIR / 'weights' / 'last.pth'}")
    print(f"results.csv: {results_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()