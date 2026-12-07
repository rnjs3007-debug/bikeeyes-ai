"""
9단계 (v3): SAM 폴리곤 라벨 품질을 자동 분류해서 사람이 볼 대상을 줄인다.

SAM 변환 결과 중 일부가 균열 모양이 아니라 bbox 영역 전체를 "뭉텅" 채운 형태로 나왔다.
2만 장 가까이를 전부 눈으로 볼 수 없으므로, 의심 후보를 자동으로 걸러낼 지표가 필요했다.

지표를 정하기까지:
- v1: 폴리곤 자기 자신의 bounding box 대비 채움 비율
      -> 대각선 균열과 수평 균열의 값이 전혀 다르게 나와 오탐이 많았음
- v2: 회전 최소 바운딩박스(cv2.minAreaRect) 대비 채움 비율
      -> 여전히 방향·모양에 따라 흔들려서 오탐이 많았음
- v3(현재): "원본 bbox 면적" 대비 폴리곤 면적 비율
      -> 비교 기준이 대상(폴리곤)에 따라 바뀌지 않아서 지표로 쓸 수 있음

분류 규칙 (bbox 줄과 폴리곤 줄은 같은 순서로 1:1 대응한다고 가정):
- unmatched        : bbox 줄 수 != 폴리곤 줄 수 -> 줄 단위 대응 불가, 별도 목록
- order_mismatch   : ratio > 1.05               -> 폴리곤이 자기 bbox보다 큼 = 다른 줄과 매칭된 것으로 의심
- elongated_normal : bbox 장단변비 >= ELONGATED_ASPECT -> 원래 가는 bbox라 정상으로 추정
- blob_suspect     : 뭉툭한 bbox 인데 ratio >= BLOB_FILL_RATIO -> 균열이 아니라 영역을 채운 것으로 의심
- ok               : 뭉툭한 bbox 인데 채움 비율이 낮음 -> 가는 균열만 따라간 정상

출력 목록 형식 (step10, step15 가 그대로 읽는다):
    img_path \t poly_label_path \t line{N} \t ratio=x.xxx \t aspect=x.xx
"""

import os
import csv
import glob
import cv2
import numpy as np
from collections import Counter

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

TARGET_ROOTS = [
    os.path.join(OUT_ROOT, "source_A_only4_base_viewpoint_filtered"),
    os.path.join(OUT_ROOT, "source_B_testbed_real"),
]

ORDER_MISMATCH_RATIO = 1.05
ELONGATED_ASPECT = 3.0
BLOB_FILL_RATIO = 0.35

BLOB_LIST = os.path.join(OUT_ROOT, "blob_suspect_list.txt")
ORDER_LIST = os.path.join(OUT_ROOT, "order_mismatch_list.txt")
ELONGATED_LIST = os.path.join(OUT_ROOT, "elongated_normal_list.txt")
UNMATCHED_LIST = os.path.join(OUT_ROOT, "unmatched_count_list.txt")
SUMMARY_CSV = os.path.join(OUT_ROOT, "step9_v3_classify_summary.csv")

IMG_EXTS = [".jpg", ".jpeg", ".png"]


def find_image(images_dir, stem):
    for ext in IMG_EXTS:
        candidate = os.path.join(images_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f.readlines() if l.strip()]


def polygon_area_px(coords_norm, img_w, img_h):
    pts = np.array(
        [[coords_norm[i] * img_w, coords_norm[i + 1] * img_h]
         for i in range(0, len(coords_norm) - 1, 2)],
        dtype=np.float32,
    )
    if len(pts) < 3:
        return 0.0
    return float(cv2.contourArea(pts))


def classify(ratio, aspect):
    if ratio > ORDER_MISMATCH_RATIO:
        return "order_mismatch"
    if aspect >= ELONGATED_ASPECT:
        return "elongated_normal"
    if ratio >= BLOB_FILL_RATIO:
        return "blob_suspect"
    return "ok"


lists = {"blob_suspect": [], "order_mismatch": [], "elongated_normal": []}
unmatched = []
summary_rows = []

for root in TARGET_ROOTS:
    if not os.path.isdir(root):
        print(f"[건너뜀] 폴더 없음: {root}")
        continue

    for split_dir in sorted(glob.glob(os.path.join(root, "*"))):
        poly_dir = os.path.join(split_dir, "labels_polygon")
        bbox_dir = os.path.join(split_dir, "labels")
        images_dir = os.path.join(split_dir, "images")
        if not os.path.isdir(poly_dir):
            continue

        counter = Counter()
        for poly_path in sorted(glob.glob(os.path.join(poly_dir, "*.txt"))):
            stem = os.path.splitext(os.path.basename(poly_path))[0]
            poly_lines = read_lines(poly_path)
            if not poly_lines:
                continue  # negative(빈 라벨)

            bbox_path = os.path.join(bbox_dir, stem + ".txt")
            bbox_lines = read_lines(bbox_path)
            img_path = find_image(images_dir, stem)
            if img_path is None:
                continue

            if len(bbox_lines) != len(poly_lines):
                unmatched.append(f"{img_path}\t{poly_path}\tbbox={len(bbox_lines)}\tpoly={len(poly_lines)}")
                counter["unmatched"] += 1
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            for line_idx, (b_line, p_line) in enumerate(zip(bbox_lines, poly_lines)):
                b_parts = b_line.split()
                p_parts = p_line.split()
                if len(b_parts) < 5 or len(p_parts) < 7:
                    counter["invalid"] += 1
                    continue

                _, _, bw, bh = map(float, b_parts[1:5])
                box_w_px, box_h_px = bw * img_w, bh * img_h
                bbox_area = box_w_px * box_h_px
                if bbox_area <= 0:
                    counter["invalid"] += 1
                    continue

                poly_area = polygon_area_px(list(map(float, p_parts[1:])), img_w, img_h)
                ratio = poly_area / bbox_area
                aspect = max(box_w_px, box_h_px) / max(1e-6, min(box_w_px, box_h_px))

                category = classify(ratio, aspect)
                counter[category] += 1
                if category in lists:
                    lists[category].append(
                        f"{img_path}\t{poly_path}\tline{line_idx}\tratio={ratio:.3f}\taspect={aspect:.2f}"
                    )

        summary_rows.append({
            "source": os.path.basename(root),
            "split": os.path.basename(split_dir),
            "ok": counter["ok"],
            "blob_suspect": counter["blob_suspect"],
            "order_mismatch": counter["order_mismatch"],
            "elongated_normal": counter["elongated_normal"],
            "unmatched_images": counter["unmatched"],
            "invalid_lines": counter["invalid"],
        })
        print(f"{os.path.basename(root)}/{os.path.basename(split_dir)}: {dict(counter)}")

for name, path in [("blob_suspect", BLOB_LIST), ("order_mismatch", ORDER_LIST),
                   ("elongated_normal", ELONGATED_LIST)]:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lists[name]) + ("\n" if lists[name] else ""))

with open(UNMATCHED_LIST, "w", encoding="utf-8") as f:
    f.write("\n".join(unmatched) + ("\n" if unmatched else ""))

with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else ["source"])
    writer.writeheader()
    writer.writerows(summary_rows)

suspect_total = len(lists["blob_suspect"]) + len(lists["order_mismatch"])
print("\n===== 분류 결과 =====")
print(f"blob_suspect     : {len(lists['blob_suspect'])}개 -> {BLOB_LIST}")
print(f"order_mismatch   : {len(lists['order_mismatch'])}개 -> {ORDER_LIST}")
print(f"  (사람 검수 대상 합계: {suspect_total}개)")
print(f"elongated_normal : {len(lists['elongated_normal'])}개 -> {ELONGATED_LIST}")
print(f"unmatched(줄 수 불일치) 이미지: {len(unmatched)}개 -> {UNMATCHED_LIST}")
print("\n다음 단계: step10_v2_generate_review_queue.py 로 검수용 비교 이미지 생성")
