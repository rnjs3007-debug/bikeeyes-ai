"""
source_A_only4_base_viewpoint_filtered_clean 안의 각 split(labels 폴더)에서
class 0(선형) / class 1(거북등) 인스턴스 개수를 센다.
"""

import os
import glob

ROOT = r"D:\Hanium_Bike_AI\segmentation_crack\source_A_only4_base_viewpoint_filtered_clean"
SPLITS = ["train", "val", "test"]

for split in SPLITS:
    labels_dir = os.path.join(ROOT, split, "labels")
    if not os.path.isdir(labels_dir):
        print(f"[건너뜀] 없음: {labels_dir}")
        continue

    linear_count = 0
    alligator_count = 0
    empty_files = 0

    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))

    for lbl_path in label_files:
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        if not lines:
            empty_files += 1
            continue

        for line in lines:
            cls_id = line.split()[0]
            if cls_id == "0":
                linear_count += 1
            elif cls_id == "1":
                alligator_count += 1

    print(f"{split}: 파일 {len(label_files)}개 (빈 라벨 {empty_files}개)")
    print(f"  선형(0): {linear_count}개")
    print(f"  거북등(1): {alligator_count}개")
    print()
