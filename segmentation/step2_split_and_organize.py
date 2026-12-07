"""
2단계: step1에서 분리한 두 묶음을 학습용 폴더 구조로 정리한다.

B (테스트베드, _pool_testbed)
- 원본 그룹(new_crack{N}) 단위로 train / val / test_holdout 을 4 : 1 : 1 로 나눈다.
- 같은 원본에서 나온 증강본(aug_..._from_new_crack{N})은 반드시 같은 split으로 간다.
  이미지 단위로 무작위 분할하면 증강 "형제"가 train과 test에 흩어져서
  test 점수가 실제보다 높게 나온다(데이터 누수). 그래서 그룹째로 배정한다.

A (공공데이터, _pool_public)
- 이후 Base 학습용으로만 쓰므로 원래 split(train/val/test)을 그대로 유지해서 복사한다.

결과:
  OUT_ROOT/source_B_testbed_real/{train,val,test_holdout}/{images,labels}
  OUT_ROOT/source_A_only4_base/{train,val,test}/{images,labels}
"""

import os
import csv
import random
import shutil
from collections import defaultdict

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

POOL_B = os.path.join(OUT_ROOT, "_pool_testbed")
POOL_A = os.path.join(OUT_ROOT, "_pool_public")
POOL_INDEX_CSV = os.path.join(OUT_ROOT, "pool_index.csv")

DEST_B = os.path.join(OUT_ROOT, "source_B_testbed_real")
DEST_A = os.path.join(OUT_ROOT, "source_A_only4_base")
SPLIT_REPORT_CSV = os.path.join(OUT_ROOT, "source_B_group_split.csv")

RANDOM_SEED = 42
B_RATIO = {"train": 4, "val": 1, "test_holdout": 1}


def copy_item(pool_root, image_name, dest_split_dir):
    stem = os.path.splitext(image_name)[0]
    src_img = os.path.join(pool_root, "images", image_name)
    src_lbl = os.path.join(pool_root, "labels", stem + ".txt")

    os.makedirs(os.path.join(dest_split_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(dest_split_dir, "labels"), exist_ok=True)

    if not os.path.exists(src_img):
        return False
    shutil.copy2(src_img, os.path.join(dest_split_dir, "images"))
    if os.path.exists(src_lbl):
        shutil.copy2(src_lbl, os.path.join(dest_split_dir, "labels"))
    return True


# ---------- 인덱스 로드 ----------
rows = []
with open(POOL_INDEX_CSV, "r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

rows_b = [r for r in rows if r["source"] == "B"]
rows_a = [r for r in rows if r["source"] == "A"]

# ---------- B: 원본 그룹 단위 분할 ----------
groups = defaultdict(list)
for r in rows_b:
    groups[r["origin"]].append(r)

group_names = sorted(groups.keys())
random.Random(RANDOM_SEED).shuffle(group_names)

total_ratio = sum(B_RATIO.values())
n_val = round(len(group_names) * B_RATIO["val"] / total_ratio)
n_test = round(len(group_names) * B_RATIO["test_holdout"] / total_ratio)

group_to_split = {}
for i, g in enumerate(group_names):
    if i < n_val:
        group_to_split[g] = "val"
    elif i < n_val + n_test:
        group_to_split[g] = "test_holdout"
    else:
        group_to_split[g] = "train"

split_image_count = defaultdict(int)
split_group_count = defaultdict(int)
report_rows = []

for g, items in groups.items():
    split = group_to_split[g]
    split_group_count[split] += 1
    for r in items:
        if copy_item(POOL_B, r["image_name"], os.path.join(DEST_B, split)):
            split_image_count[split] += 1
        report_rows.append({"origin": g, "image_name": r["image_name"], "split": split})

with open(SPLIT_REPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["origin", "image_name", "split"])
    writer.writeheader()
    writer.writerows(report_rows)

# 같은 그룹이 두 split에 걸쳐 있지 않은지 재확인
group_splits = defaultdict(set)
for r in report_rows:
    group_splits[r["origin"]].add(r["split"])
leaked = [g for g, s in group_splits.items() if len(s) > 1]

print("===== B (테스트베드) 그룹 단위 분할 =====")
for split in ["train", "val", "test_holdout"]:
    print(f"  {split:13s}: {split_group_count[split]:5d}그룹 / {split_image_count[split]:5d}장")
print(f"  split을 넘나든 그룹: {len(leaked)}개 (0이어야 정상)")
print(f"  분할 기록: {SPLIT_REPORT_CSV}")

# ---------- A: 기존 split 유지 복사 ----------
a_count = defaultdict(int)
for r in rows_a:
    split = r["original_split"]
    if copy_item(POOL_A, r["image_name"], os.path.join(DEST_A, split)):
        a_count[split] += 1

print("\n===== A (공공데이터) 기존 split 유지 =====")
for split in ["train", "val", "test"]:
    print(f"  {split:5s}: {a_count[split]:5d}장")

print("\n다음 단계: step3_fix_class_id.py (5클래스 체계의 4 -> 단일 클래스 0)")
