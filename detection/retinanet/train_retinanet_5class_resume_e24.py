from pathlib import Path
import csv
import time
import random
import math

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from torchvision.transforms import functional as F
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models import ResNet50_Weights
from torchmetrics.detection.mean_ap import MeanAveragePrecision


# ============================================================
# RetinaNet 5CLASS Resume 학습 코드
# - last.pth에서 epoch=23 로드
# - 24 epoch부터 30 epoch까지 이어서 학습
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

DATASET_DIR = BASE_DIR / "05_datasets" / "YOLO_640_5class_final"

OUTPUT_DIR = (
    BASE_DIR
    / "07_results"
    / "retinanet_train"
    / "retinanet_resnet50_fpn_5class_e30"
)

RESUME_FROM = OUTPUT_DIR / "weights" / "last.pth"

CLASS_NAMES = [
    "manhole",
    "pothole",
    "flood_area",
    "bollard",
    "crack",
]

NUM_CLASSES = len(CLASS_NAMES) + 1  # background 포함, 총 6

EPOCHS = 30
BATCH_SIZE = 2
VAL_LIMIT = 3000

LR = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
SEED = 42
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = True


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def collect_images(image_dir):
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    files = []
    for ext in exts:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(files)


def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h

    x1 = max(0, min(img_w, x1))
    y1 = max(0, min(img_h, y1))
    x2 = max(0, min(img_w, x2))
    y2 = max(0, min(img_h, y2))

    return x1, y1, x2, y2


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


class YoloTxtDataset(Dataset):
    def __init__(self, dataset_dir, split, limit=None):
        self.image_dir = dataset_dir / "images" / split
        self.label_dir = dataset_dir / "labels" / split

        if not self.image_dir.exists():
            raise FileNotFoundError(f"이미지 폴더 없음: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(f"라벨 폴더 없음: {self.label_dir}")

        image_files = collect_images(self.image_dir)

        valid_files = []
        for img_path in image_files:
            label_path = self.label_dir / f"{img_path.stem}.txt"
            if label_path.exists() and label_path.stat().st_size > 0:
                valid_files.append(img_path)

        if limit is not None:
            valid_files = valid_files[:limit]

        self.image_files = valid_files

        print(f"[{split}] 사용 이미지 수: {len(self.image_files)}")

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
            for line in f:
                line = line.strip()
                if not line:
                    continue

                cls_id, xc, yc, bw, bh = line.split()
                cls_id = int(float(cls_id))
                xc, yc, bw, bh = map(float, [xc, yc, bw, bh])

                if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                    raise ValueError(f"클래스 번호 오류: {label_path}, class={cls_id}")

                x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])

                # RetinaNet은 0번이 background이므로 YOLO class id에 +1
                labels.append(cls_id + 1)

        if len(boxes) == 0:
            raise ValueError(f"유효한 bbox 없음: {label_path}")

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }

        return F.to_tensor(img), target


def build_model():
    model = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=NUM_CLASSES,
        trainable_backbone_layers=5,
    )
    return model


def save_model(path, model, optimizer, epoch, best_map50):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_map50": best_map50,
            "class_names": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
        },
        path,
    )


def load_model(path, model, optimizer):
    if not path.exists():
        raise FileNotFoundError(f"이어받기 파일 없음: {path}")

    ckpt = torch.load(path, map_location=DEVICE)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    saved_epoch = int(ckpt["epoch"])
    start_epoch = saved_epoch + 1
    best_map50 = float(ckpt.get("best_map50", -1.0))

    print("=" * 80)
    print("[RESUME] last.pth 로드 완료")
    print(f"[RESUME] 저장된 epoch: {saved_epoch}")
    print(f"[RESUME] 다음 시작 epoch: {start_epoch}")
    print(f"[RESUME] best_mAP50: {best_map50}")
    print("=" * 80)

    return start_epoch, best_map50


def train_one_epoch(model, loader, optimizer, scaler, epoch):
    model.train()
    total_loss = 0.0

    pbar = tqdm(loader, desc=f"Train {epoch}/{EPOCHS}", ncols=120)

    for step, (images, targets) in enumerate(pbar, start=1):
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(USE_AMP and DEVICE == "cuda"),
        ):
            loss_dict = model(images, targets)
            loss = sum(v for v in loss_dict.values())

        loss_value = float(loss.detach().cpu())

        if not math.isfinite(loss_value):
            raise RuntimeError(f"비정상 loss 발생: {loss_value}")

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss_value
        avg_loss = total_loss / step

        pbar.set_postfix(loss=f"{loss_value:.4f}", avg=f"{avg_loss:.4f}")

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, epoch):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    pbar = tqdm(loader, desc=f"Val {epoch}/{EPOCHS}", ncols=120)

    for images, targets in pbar:
        images = [img.to(DEVICE) for img in images]
        outputs = model(images)

        preds = []
        gts = []

        for out in outputs:
            preds.append({
                "boxes": out["boxes"].detach().cpu(),
                "scores": out["scores"].detach().cpu(),
                "labels": out["labels"].detach().cpu(),
            })

        for target in targets:
            gts.append({
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
            })

        metric.update(preds, gts)

    result = metric.compute()

    return {
        "map50_95": float(result["map"]),
        "map50": float(result["map_50"]),
        "map75": float(result["map_75"]),
    }


def ensure_results_csv(results_csv):
    if not results_csv.exists():
        with open(results_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "time_sec",
                "train_loss",
                "mAP50-95",
                "mAP50",
                "mAP75",
                "lr",
            ])


def main():
    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "weights").mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RetinaNet 5CLASS 이어서 학습 시작")
    print("=" * 80)
    print(f"DATASET : {DATASET_DIR}")
    print(f"OUTPUT  : {OUTPUT_DIR}")
    print(f"RESUME  : {RESUME_FROM}")
    print(f"DEVICE  : {DEVICE}")
    print(f"CLASSES : {CLASS_NAMES}")
    print(f"NUM_CLASSES: {NUM_CLASSES}")
    print(f"EPOCHS  : {EPOCHS}")
    print(f"BATCH   : {BATCH_SIZE}")
    print(f"VAL_LIMIT: {VAL_LIMIT}")
    print("=" * 80)

    train_dataset = YoloTxtDataset(DATASET_DIR, "train", limit=None)
    val_dataset = YoloTxtDataset(DATASET_DIR, "val", limit=VAL_LIMIT)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE == "cuda"),
    )

    model = build_model().to(DEVICE)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.amp.GradScaler(
        device="cuda",
        enabled=(USE_AMP and DEVICE == "cuda"),
    )

    start_epoch, best_map50 = load_model(RESUME_FROM, model, optimizer)

    results_csv = OUTPUT_DIR / "results.csv"
    ensure_results_csv(results_csv)

    if start_epoch > EPOCHS:
        print(f"[안내] 이미 epoch {start_epoch - 1}까지 완료되어 추가 학습할 epoch가 없습니다.")
        return

    for epoch in range(start_epoch, EPOCHS + 1):
        start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, epoch)
        val_result = evaluate(model, val_loader, epoch)

        elapsed = time.time() - start_time
        lr = optimizer.param_groups[0]["lr"]

        # last 저장
        save_model(
            OUTPUT_DIR / "weights" / "last.pth",
            model,
            optimizer,
            epoch,
            best_map50,
        )

        # best 저장
        if val_result["map50"] > best_map50:
            best_map50 = val_result["map50"]

            save_model(
                OUTPUT_DIR / "weights" / "best.pth",
                model,
                optimizer,
                epoch,
                best_map50,
            )

            print(f"[BEST 저장] epoch={epoch}, mAP50={best_map50:.4f}")

        with open(results_csv, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{elapsed:.2f}",
                f"{train_loss:.6f}",
                f"{val_result['map50_95']:.6f}",
                f"{val_result['map50']:.6f}",
                f"{val_result['map75']:.6f}",
                f"{lr:.8f}",
            ])

        print("-" * 80)
        print(f"Epoch {epoch}/{EPOCHS} 완료")
        print(f"소요 시간: {elapsed / 60:.2f}분")
        print(f"train_loss: {train_loss:.6f}")
        print(f"mAP50-95: {val_result['map50_95']:.6f}")
        print(f"mAP50: {val_result['map50']:.6f}")
        print(f"mAP75: {val_result['map75']:.6f}")
        print(f"best_mAP50: {best_map50:.6f}")
        print("-" * 80)

    print("=" * 80)
    print("RetinaNet 5CLASS 이어서 학습 완료")
    print(f"결과 폴더: {OUTPUT_DIR}")
    print(f"best: {OUTPUT_DIR / 'weights' / 'best.pth'}")
    print(f"last: {OUTPUT_DIR / 'weights' / 'last.pth'}")
    print(f"csv : {results_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()