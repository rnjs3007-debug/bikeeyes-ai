"""
_bbox_vs_polygon_compare의 검토 대상 중,
- 미분류(review_decisions.csv에 없거나 None)
- 원본 이미지가 source_B_testbed_real 소속인 것
만 골라서 재검수용 폴더(_b_unreviewed_recheck)에 다시 시각화한다.

이미 만들어진 시각화 이미지(_bbox_vs_polygon_compare 안의 jpg)를 그대로 복사해서 쓰므로
다시 그릴 필요 없이 빠르게 준비된다.
"""

import os
import csv
import shutil

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
COMPARE_DIR = os.path.join(OUT_ROOT, "_bbox_vs_polygon_compare")
MANIFEST_PATH = os.path.join(COMPARE_DIR, "manifest.csv")
DECISIONS_PATH = os.path.join(COMPARE_DIR, "review_decisions.csv")

RECHECK_DIR = os.path.join(OUT_ROOT, "_b_unreviewed_recheck")
RECHECK_MANIFEST_PATH = os.path.join(RECHECK_DIR, "manifest.csv")

os.makedirs(RECHECK_DIR, exist_ok=True)

# ---------- manifest, decisions 로드 ----------
manifest = {}
with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        manifest[row["review_filename"]] = row

decisions = {}
if os.path.exists(DECISIONS_PATH):
    with open(DECISIONS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) == 2:
                decisions[row[0]] = row[1] if row[1] not in ("None", "") else None

# ---------- B 소속 + 미분류만 필터링 ----------
target_rows = []
for fname, row in manifest.items():
    is_unreviewed = (fname not in decisions) or (decisions.get(fname) is None)
    is_source_b = "source_B_testbed_real" in row["img_path"]
    if is_unreviewed and is_source_b:
        target_rows.append(row)

print(f"전체 검토 대상: {len(manifest)}개")
print(f"B 소속 + 미분류: {len(target_rows)}개")

# ---------- 이미지 복사 + 새 manifest 작성 ----------
new_manifest_rows = []
copied = 0
missing = 0

for row in target_rows:
    src_path = os.path.join(COMPARE_DIR, row["review_filename"])
    if not os.path.exists(src_path):
        missing += 1
        continue
    dst_path = os.path.join(RECHECK_DIR, row["review_filename"])
    shutil.copy2(src_path, dst_path)
    new_manifest_rows.append(row)
    copied += 1

with open(RECHECK_MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["review_filename", "img_path", "poly_label_path",
                                            "bbox_label_path", "line_idx", "ratio"])
    writer.writeheader()
    writer.writerows(new_manifest_rows)

print(f"\n복사 완료: {copied}개 (원본 이미지 없어서 건너뜀: {missing}개)")
print(f"저장 위치: {RECHECK_DIR}")
print(f"매니페스트: {RECHECK_MANIFEST_PATH}")
print("\n이제 review_gui_b_recheck.py 로 이 폴더만 검수하면 됩니다.")
