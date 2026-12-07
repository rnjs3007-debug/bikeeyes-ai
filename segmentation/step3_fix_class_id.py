"""
3단계: class id 일괄 변경 (4 -> 0)

원천 라벨은 5클래스 체계(0 manhole, 1 pothole, 2 flood_area, 3 bollard, 4 crack)에서
crack만 남긴 상태라 class id가 4로 되어 있다.
Segmentation 모델은 crack 전용 단일 클래스로 시작하므로 4를 0으로 바꾼다.

4가 아닌 class id가 남아 있으면 바꾸지 않고 따로 기록한다.
(only4 처리에서 다른 클래스 라벨이 남아 있다면 그 자체가 오염 신호이므로 눈으로 확인해야 함)
"""

import os
import glob
from collections import Counter

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

TARGET_ROOTS = [
    os.path.join(OUT_ROOT, "source_A_only4_base"),
    os.path.join(OUT_ROOT, "source_B_testbed_real"),
]

FROM_CLASS = "4"
TO_CLASS = "0"
UNEXPECTED_LOG = os.path.join(OUT_ROOT, "step3_unexpected_class_ids.txt")


def find_splits(root):
    splits = []
    for entry in sorted(os.listdir(root)):
        candidate = os.path.join(root, entry)
        if os.path.isdir(candidate) and os.path.isdir(os.path.join(candidate, "labels")):
            splits.append(entry)
    return splits


unexpected = []

for root in TARGET_ROOTS:
    if not os.path.isdir(root):
        print(f"[건너뜀] 폴더 없음: {root}")
        continue
    print(f"===== {root} =====")

    for split in find_splits(root):
        labels_dir = os.path.join(root, split, "labels")
        before = Counter()
        changed_files = 0

        for lbl_path in glob.glob(os.path.join(labels_dir, "*.txt")):
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]

            new_lines = []
            changed = False
            for line_idx, line in enumerate(lines):
                parts = line.split()
                before[parts[0]] += 1
                if parts[0] == FROM_CLASS:
                    parts[0] = TO_CLASS
                    changed = True
                elif parts[0] != TO_CLASS:
                    unexpected.append(f"{lbl_path}\tline{line_idx}\tclass={parts[0]}")
                new_lines.append(" ".join(parts))

            if changed:
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(new_lines) + ("\n" if new_lines else ""))
                changed_files += 1

        print(f"  {split}: 변경 전 class 분포 {dict(before)} -> {changed_files}개 파일 수정")

with open(UNEXPECTED_LOG, "w", encoding="utf-8") as f:
    f.write("\n".join(unexpected) + ("\n" if unexpected else ""))

print(f"\n4/0이 아닌 class id: {len(unexpected)}줄 -> {UNEXPECTED_LOG}")
if unexpected:
    print("[주의] 다른 클래스 라벨이 섞여 있습니다. 학습 전에 반드시 눈으로 확인하세요.")
