"""
8단계: step6 SAM 변환 결과를 무작위 샘플로 시각화해서 눈으로 확인한다.

원본 bbox(파란색)와 SAM이 만든 폴리곤(빨간색, 반투명)을 같은 이미지에 겹쳐 그린다.
폴리곤이 균열을 따라가는지, 아니면 bbox 영역 전체를 뭉텅 채우는지를 보는 용도다.
(이 확인에서 "뭉텅 채워진" 사례가 다수 발견되어 step9 자동 분류로 이어졌다.)
"""

import os
import glob
import random
import cv2
import numpy as np

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
TARGET_ROOTS = [
    os.path.join(OUT_ROOT, "source_A_only4_base"),
    os.path.join(OUT_ROOT, "source_B_testbed_real"),
]
PREVIEW_DIR = os.path.join(OUT_ROOT, "_polygon_preview")

SAMPLE_PER_ROOT = 40
RANDOM_SEED = 42
IMG_EXTS = [".jpg", ".jpeg", ".png"]


def find_image(images_dir, stem):
    for ext in IMG_EXTS:
        candidate = os.path.join(images_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def draw_bbox(img, cx, cy, w, h, color):
    img_h, img_w = img.shape[:2]
    x1 = int((cx - w / 2) * img_w)
    y1 = int((cy - h / 2) * img_h)
    x2 = int((cx + w / 2) * img_w)
    y2 = int((cy + h / 2) * img_h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)


def draw_polygon(img, coords_norm, color):
    img_h, img_w = img.shape[:2]
    pts = np.array(
        [[int(coords_norm[i] * img_w), int(coords_norm[i + 1] * img_h)]
         for i in range(0, len(coords_norm) - 1, 2)],
        dtype=np.int32,
    ).reshape((-1, 1, 2))
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color=color)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, dst=img)
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)


os.makedirs(PREVIEW_DIR, exist_ok=True)
rng = random.Random(RANDOM_SEED)
saved = 0

for root in TARGET_ROOTS:
    candidates = []
    for poly_dir in glob.glob(os.path.join(root, "*", "labels_polygon")):
        split_dir = os.path.dirname(poly_dir)
        for poly_path in glob.glob(os.path.join(poly_dir, "*.txt")):
            if os.path.getsize(poly_path) > 0:
                candidates.append((split_dir, poly_path))

    picks = rng.sample(candidates, min(SAMPLE_PER_ROOT, len(candidates)))
    print(f"{root}: 폴리곤 라벨 {len(candidates)}개 중 {len(picks)}개 샘플")

    for split_dir, poly_path in picks:
        stem = os.path.splitext(os.path.basename(poly_path))[0]
        img_path = find_image(os.path.join(split_dir, "images"), stem)
        bbox_path = os.path.join(split_dir, "labels", stem + ".txt")
        if img_path is None:
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        if os.path.exists(bbox_path):
            with open(bbox_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5:
                        draw_bbox(img, *map(float, parts[1:5]), color=(255, 0, 0))

        with open(poly_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 7:
                    draw_polygon(img, list(map(float, parts[1:])), color=(0, 0, 255))

        split_name = os.path.basename(split_dir)
        source_name = os.path.basename(root)
        out_name = f"{source_name}__{split_name}__{stem}.jpg"
        cv2.imwrite(os.path.join(PREVIEW_DIR, out_name), img)
        saved += 1

print(f"\n미리보기 {saved}장 저장: {PREVIEW_DIR}")
print("파란색 = 원본 bbox, 빨간색 = SAM 폴리곤")
