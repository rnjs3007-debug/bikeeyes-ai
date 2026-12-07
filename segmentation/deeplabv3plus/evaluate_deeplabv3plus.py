import os
import time
import csv
import cv2
import torch
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

MODEL_PATH = "/mnt/d/Hanium_Bike_AI/06_models/deeplabv3plus/best_model.pt"

TEST_IMAGE_DIR = "/mnt/d/Hanium_Bike_AI/05_datasets/segmentation_crack/crack_dataset/test/images"
TEST_MASK_DIR  = "/mnt/d/Hanium_Bike_AI/05_datasets/segmentation_crack/crack_dataset/test/masks"

OUTPUT_DIR = "/mnt/d/Hanium_Bike_AI/06_models/deeplabv3plus/eval_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = 512
MASK_THRESH = 0.5
WARMUP = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

def load_model():
    model = smp.DeepLabV3Plus(
        encoder_name="resnet101",
        encoder_weights=None,
        in_channels=3,
        classes=2
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    aug = transform(image=img)
    tensor = aug["image"].unsqueeze(0).to(DEVICE)
    return tensor

def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0).astype(np.uint8)
    return mask

def calc_metrics(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()

    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    pixel_acc = (tp + tn) / (tp + tn + fp + fn + eps)

    return iou, dice, precision, recall, pixel_acc, tp, fp, fn, tn

@torch.no_grad()
def main():
    print("========== DeepLabV3+ Evaluation ==========")
    print("device:", DEVICE)
    if DEVICE.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    model = load_model()

    image_files = sorted([f for f in os.listdir(TEST_IMAGE_DIR)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    print("test images:", len(image_files))
    print("input size:", IMAGE_SIZE, "x", IMAGE_SIZE)
    print("model:", MODEL_PATH)

    # Warmup
    print("\n[INFO] warmup start")
    for f in tqdm(image_files[:WARMUP], desc="warmup"):
        img_path = os.path.join(TEST_IMAGE_DIR, f)
        x = preprocess_image(img_path)
        torch.cuda.synchronize()
        _ = model(x)
        torch.cuda.synchronize()
    print("[INFO] warmup done")

    rows = []

    total_tp = total_fp = total_fn = total_tn = 0
    total_forward_time = 0.0

    for f in tqdm(image_files, desc="evaluate"):
        img_path = os.path.join(TEST_IMAGE_DIR, f)
        mask_name = os.path.splitext(f)[0] + ".png"
        mask_path = os.path.join(TEST_MASK_DIR, mask_name)

        if not os.path.exists(mask_path):
            print("[WARN] mask 없음:", mask_path)
            continue

        x = preprocess_image(img_path)
        gt = load_mask(mask_path)

        torch.cuda.synchronize()
        start = time.perf_counter()

        output = model(x)

        torch.cuda.synchronize()
        end = time.perf_counter()

        total_forward_time += (end - start)

        prob = torch.softmax(output, dim=1)[0, 1].detach().cpu().numpy()
        pred = (prob > MASK_THRESH).astype(np.uint8)

        iou, dice, precision, recall, pixel_acc, tp, fp, fn, tn = calc_metrics(pred, gt)

        rows.append({
            "image_name": f,
            "iou": iou,
            "dice_f1": dice,
            "precision": precision,
            "recall": recall,
            "pixel_accuracy": pixel_acc,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn
        })

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    eps = 1e-7
    miou = total_tp / (total_tp + total_fp + total_fn + eps)
    dice = (2 * total_tp) / (2 * total_tp + total_fp + total_fn + eps)
    precision = total_tp / (total_tp + total_fp + eps)
    recall = total_tp / (total_tp + total_fn + eps)
    pixel_acc = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn + eps)

    avg_ms = total_forward_time / len(rows) * 1000
    fps = 1000 / avg_ms

    summary = {
        "model": "DeepLabV3+ ResNet101",
        "model_path": MODEL_PATH,
        "test_image_dir": TEST_IMAGE_DIR,
        "test_mask_dir": TEST_MASK_DIR,
        "num_test_images": len(rows),
        "input_size": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        "batch_size": 1,
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "mask_threshold": MASK_THRESH,
        "mIoU_crack": miou,
        "Dice_F1": dice,
        "Precision": precision,
        "Recall": recall,
        "Pixel_Accuracy": pixel_acc,
        "avg_forward_ms_per_image": avg_ms,
        "FPS": fps
    }

    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "deeplabv3plus_per_image_metrics.csv"), index=False)
    pd.DataFrame([summary]).to_csv(os.path.join(OUTPUT_DIR, "deeplabv3plus_metrics_summary.csv"), index=False)

    print("\n========== DeepLabV3+ 최종 평가 결과 ==========")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\n[OK] 저장 완료")
    print(os.path.join(OUTPUT_DIR, "deeplabv3plus_metrics_summary.csv"))
    print(os.path.join(OUTPUT_DIR, "deeplabv3plus_per_image_metrics.csv"))

if __name__ == "__main__":
    main()
