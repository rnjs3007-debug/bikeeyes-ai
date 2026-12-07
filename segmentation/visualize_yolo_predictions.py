"""
YOLOv8-seg (finetune_testbed_v3-2/best.pt)로 test_holdout_raw_only 중 일부를 추론하고,
원본 이미지 위에 정답 마스크(초록)와 모델 예측 마스크(빨강)를 겹쳐서 시각화한다.
겹치는 부분(정답과 예측이 모두 있는 곳)은 노란색으로 표시.

DeepLabv3+ 시각화와 동일한 방식으로 만들어, 두 결과를 같은 기준으로 비교할 수 있게 한다.
class(선형/거북등) 구분 없이, "노면파손 있음/없음"으로 합쳐서 비교한다.
"""

import os
import random
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = r"D:\Hanium_Bike_AI\segmentation_crack\runs\finetune_testbed_v3-2\weights\best.pt"
TEST_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack\source_B_testbed_real_clean\test_holdout_raw_only"
IMAGES_DIR = os.path.join(TEST_ROOT, "images")
LABELS_DIR = os.path.join(TEST_ROOT, "labels")
OUTPUT_DIR = os.path.join(TEST_ROOT, "_yolo_visual_compare")

SAMPLE_SIZE = 30
SEED = 42
CONF_THRESHOLD = 0.25
IMG_EXTS = [".jpg", ".jpeg", ".png"]

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED)

print("모델 로딩 중...")
model = YOLO(MODEL_PATH)

all_images = sorted([f for f in os.listdir(IMAGES_DIR)
                      if os.path.splitext(f)[1].lower() in IMG_EXTS])
sample = random.sample(all_images, min(SAMPLE_SIZE, len(all_images)))

print(f"전체 {len(all_images)}장 중 {len(sample)}장 시각화")


def load_gt_mask(label_path, img_w, img_h):
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if not os.path.exists(label_path):
        return mask

    with open(label_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    for line in lines:
        parts = line.split()
        coords = list(map(float, parts[1:]))
        points = []
        for i in range(0, len(coords), 2):
            x = int(coords[i] * img_w)
            y = int(coords[i + 1] * img_h)
            points.append([x, y])
        if len(points) < 3:
            continue
        points = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [points], color=1)

    return mask


for img_name in sample:
    stem = os.path.splitext(img_name)[0]
    img_path = os.path.join(IMAGES_DIR, img_name)
    label_path = os.path.join(LABELS_DIR, stem + ".txt")

    img_bgr = cv2.imread(img_path)
    img_h, img_w = img_bgr.shape[:2]

    gt_mask = load_gt_mask(label_path, img_w, img_h)

    results = model.predict(source=img_path, conf=CONF_THRESHOLD, imgsz=640, verbose=False)
    result = results[0]

    pred_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if result.masks is not None:
        masks_data = result.masks.data.cpu().numpy()
        for m in masks_data:
            m_resized = cv2.resize(m, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            pred_mask = np.logical_or(pred_mask, m_resized > 0.5).astype(np.uint8)

    overlay = img_bgr.copy()
    green_layer = np.zeros_like(img_bgr)
    green_layer[:, :, 1] = gt_mask * 255
    red_layer = np.zeros_like(img_bgr)
    red_layer[:, :, 2] = pred_mask * 255

    combined = cv2.addWeighted(overlay, 1.0, green_layer, 0.5, 0)
    combined = cv2.addWeighted(combined, 1.0, red_layer, 0.5, 0)

    intersection = np.logical_and(gt_mask == 1, pred_mask == 1).sum()
    union = np.logical_or(gt_mask == 1, pred_mask == 1).sum()
    iou = intersection / union if union > 0 else 1.0

    cv2.putText(combined, f"IoU={iou:.2f} (green=GT, red=Pred, yellow=overlap)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    out_path = os.path.join(OUTPUT_DIR, f"{stem}_compare.jpg")
    cv2.imwrite(out_path, combined)

print(f"\n시각화 완료. 저장 위치: {OUTPUT_DIR}")
print("green=정답, red=예측, yellow=둘 다 겹치는 부분(잘 맞춘 곳)")
