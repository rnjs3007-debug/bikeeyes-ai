"""
10단계 (v2): step9 에서 의심으로 분류된 항목(blob_suspect + order_mismatch)을
사람이 검수할 수 있도록 bbox + 폴리곤을 겹쳐 그린 비교 이미지와 manifest를 만든다.

- 파란색 사각형 = 원본 bbox
- 빨간색 반투명 = SAM 폴리곤
- 왼쪽 위 글자   = 분류 이름과 채움 비율(ratio)

한 장의 이미지에 의심 줄이 여러 개면 줄마다 따로 비교 이미지를 만든다
(검수 결과를 line 단위로 라벨에 반영해야 하므로).

생성물:
  _bbox_vs_polygon_compare/review_XXXXXX.jpg
  _bbox_vs_polygon_compare/manifest.csv
    (review_filename, img_path, poly_label_path, bbox_label_path, line_idx, ratio)
manifest 형식은 review_gui.py / step14 / step18 이 그대로 읽는다.
"""

import os
import csv
import cv2
import numpy as np

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
INPUT_LISTS = [
    ("blob_suspect", os.path.join(OUT_ROOT, "blob_suspect_list.txt")),
    ("order_mismatch", os.path.join(OUT_ROOT, "order_mismatch_list.txt")),
]

COMPARE_DIR = os.path.join(OUT_ROOT, "_bbox_vs_polygon_compare")
MANIFEST_PATH = os.path.join(COMPARE_DIR, "manifest.csv")

MAX_SIDE = 960  # 검수 화면용으로 큰 이미지는 줄여서 저장

os.makedirs(COMPARE_DIR, exist_ok=True)


def get_bbox_label_path(poly_label_path):
    return poly_label_path.replace("labels_polygon", "labels")


def draw_bbox(img, cx, cy, w, h, img_w, img_h, color):
    x1 = int((cx - w / 2) * img_w)
    y1 = int((cy - h / 2) * img_h)
    x2 = int((cx + w / 2) * img_w)
    y2 = int((cy + h / 2) * img_h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)


def draw_polygon(img, coords_norm, img_w, img_h, color):
    points = []
    for i in range(0, len(coords_norm) - 1, 2):
        points.append([int(coords_norm[i] * img_w), int(coords_norm[i + 1] * img_h)])
    points = np.array(points, dtype=np.int32).reshape((-1, 1, 2))

    overlay = img.copy()
    cv2.fillPoly(overlay, [points], color=color)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, dst=img)
    cv2.polylines(img, [points], isClosed=True, color=color, thickness=2)


def resize_for_review(img):
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


manifest_rows = []
review_idx = 0
skipped = 0

for category, list_path in INPUT_LISTS:
    if not os.path.exists(list_path):
        print(f"[경고] 목록 파일 없음, 건너뜀: {list_path}")
        continue

    with open(list_path, "r", encoding="utf-8") as f:
        entries = [l.strip() for l in f.readlines() if l.strip()]
    print(f"{category}: {len(entries)}개 항목 처리 중...")

    for entry in entries:
        parts = entry.split("\t")
        # 형식: img_path \t poly_label_path \t lineN \t ratio=x.xxx \t aspect=x.xx
        img_path = parts[0]
        poly_label_path = parts[1]
        line_idx = int(parts[2].replace("line", ""))
        ratio = float(parts[3].replace("ratio=", ""))

        bbox_label_path = get_bbox_label_path(poly_label_path)
        if not os.path.exists(bbox_label_path) or not os.path.exists(poly_label_path):
            skipped += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue
        img_h, img_w = img.shape[:2]

        with open(bbox_label_path, "r", encoding="utf-8") as f:
            bbox_lines = [l.strip() for l in f.readlines() if l.strip()]
        with open(poly_label_path, "r", encoding="utf-8") as f:
            poly_lines = [l.strip() for l in f.readlines() if l.strip()]
        if line_idx >= len(bbox_lines) or line_idx >= len(poly_lines):
            skipped += 1
            continue

        cx, cy, w, h = map(float, bbox_lines[line_idx].split()[1:5])
        draw_bbox(img, cx, cy, w, h, img_w, img_h, color=(255, 0, 0))
        coords = list(map(float, poly_lines[line_idx].split()[1:]))
        draw_polygon(img, coords, img_w, img_h, color=(0, 0, 255))

        img = resize_for_review(img)
        cv2.putText(img, f"{category} ratio={ratio:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        out_fname = f"review_{review_idx:06d}.jpg"
        cv2.imwrite(os.path.join(COMPARE_DIR, out_fname), img)
        manifest_rows.append({
            "review_filename": out_fname,
            "img_path": img_path,
            "poly_label_path": poly_label_path,
            "bbox_label_path": bbox_label_path,
            "line_idx": line_idx,
            "ratio": ratio,
        })
        review_idx += 1

with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["review_filename", "img_path", "poly_label_path",
                                            "bbox_label_path", "line_idx", "ratio"])
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"\n검수용 이미지 {len(manifest_rows)}장 생성 (건너뜀 {skipped}개)")
print(f"저장 위치: {COMPARE_DIR}")
print(f"매니페스트: {MANIFEST_PATH}")
print("\n다음 단계: review_gui.py 로 [선형]/[거북등]/[제외] 분류 -> step14_apply_review.py")
