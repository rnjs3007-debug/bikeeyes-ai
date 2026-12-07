"""
elongated_normal_list.txt (원래 가는 bbox라 정상으로 추정했던 1,147개)를
별도 폴더(_elongated_review)에서 같은 방식(bbox+폴리곤 겹쳐 그리기)으로 검수 준비한다.

기존 _bbox_vs_polygon_compare(3,123개, 이미 검수 완료/반영됨)와 섞이지 않도록
완전히 독립된 폴더/매니페스트를 사용한다.
"""

import os
import csv
import cv2
import numpy as np

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
LIST_PATH = os.path.join(OUT_ROOT, "elongated_normal_list.txt")

REVIEW_DIR = os.path.join(OUT_ROOT, "_elongated_review")
MANIFEST_PATH = os.path.join(REVIEW_DIR, "manifest.csv")

os.makedirs(REVIEW_DIR, exist_ok=True)


def get_bbox_label_path(poly_label_path):
    return poly_label_path.replace("labels_polygon", "labels")


def draw_bbox(img, cx, cy, w, h, img_w, img_h, color):
    x_center, y_center = cx * img_w, cy * img_h
    box_w, box_h = w * img_w, h * img_h
    x1 = int(x_center - box_w / 2)
    y1 = int(y_center - box_h / 2)
    x2 = int(x_center + box_w / 2)
    y2 = int(y_center + box_h / 2)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)


def draw_polygon(img, coords_norm, img_w, img_h, color):
    points = []
    for i in range(0, len(coords_norm), 2):
        x = int(coords_norm[i] * img_w)
        y = int(coords_norm[i + 1] * img_h)
        points.append([x, y])
    points = np.array(points, dtype=np.int32).reshape((-1, 1, 2))

    overlay = img.copy()
    cv2.fillPoly(overlay, [points], color=color)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, dst=img)
    cv2.polylines(img, [points], isClosed=True, color=color, thickness=2)


manifest_rows = []
total_processed = 0

if not os.path.exists(LIST_PATH):
    print(f"[에러] 목록 파일 없음: {LIST_PATH}")
else:
    with open(LIST_PATH, "r", encoding="utf-8") as f:
        entries = [l.strip() for l in f.readlines() if l.strip()]

    print(f"{LIST_PATH} 처리 중 ({len(entries)}개 항목)...")

    for idx, entry in enumerate(entries):
        parts = entry.split("\t")
        # 형식: img_path \t poly_label_path \t lineN \t ratio=x.xxx \t aspect=x.xx
        img_path = parts[0]
        poly_label_path = parts[1]
        line_idx = int(parts[2].replace("line", ""))
        ratio = float(parts[3].replace("ratio=", ""))

        bbox_label_path = get_bbox_label_path(poly_label_path)
        if not os.path.exists(bbox_label_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        with open(bbox_label_path, "r", encoding="utf-8") as f:
            bbox_lines = [l.strip() for l in f.readlines() if l.strip()]
        with open(poly_label_path, "r", encoding="utf-8") as f:
            poly_lines = [l.strip() for l in f.readlines() if l.strip()]

        if line_idx >= len(bbox_lines) or line_idx >= len(poly_lines):
            continue

        b_parts = bbox_lines[line_idx].split()
        cx, cy, w, h = map(float, b_parts[1:5])
        draw_bbox(img, cx, cy, w, h, img_w, img_h, color=(255, 0, 0))

        p_parts = poly_lines[line_idx].split()
        coords = list(map(float, p_parts[1:]))
        draw_polygon(img, coords, img_w, img_h, color=(0, 0, 255))

        cv2.putText(img, f"elongated ratio={ratio:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        out_fname = f"elongated_{idx:06d}.jpg"
        out_path = os.path.join(REVIEW_DIR, out_fname)
        cv2.imwrite(out_path, img)

        manifest_rows.append({
            "review_filename": out_fname,
            "img_path": img_path,
            "poly_label_path": poly_label_path,
            "bbox_label_path": bbox_label_path,
            "line_idx": line_idx,
            "ratio": ratio,
        })
        total_processed += 1

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review_filename", "img_path", "poly_label_path",
                                                "bbox_label_path", "line_idx", "ratio"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\n총 {total_processed}장 생성 완료.")
    print(f"저장 위치: {REVIEW_DIR}")
    print(f"매니페스트: {MANIFEST_PATH}")
