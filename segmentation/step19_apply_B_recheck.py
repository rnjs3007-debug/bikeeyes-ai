"""
_b_unreviewed_recheck의 review_decisions.csv를 읽어서 반영한다.

판단 기준 (원래 목적: "crack이 진짜 안 보이는 것"만 복원):
- "linear" 또는 "alligator"로 판단 = crack이 실제로 보이고, 형태도 확인됨
  -> 이 이미지는 최종 제외 목록에서 뺀다 (다시 학습에 포함시킴)
     해당 줄의 class id도 확정 반영 (0 또는 1)
- "exclude"로 판단 = 정말 crack이 없거나(그림자 등), 있어도 라벨이 틀림
  -> 계속 제외 유지
- 미분류(다시 판단 안 함) -> 안전하게 계속 제외 유지 (복원하지 않음)
"""

import os
import csv
from collections import defaultdict

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
RECHECK_DIR = os.path.join(OUT_ROOT, "_b_unreviewed_recheck")
MANIFEST_PATH = os.path.join(RECHECK_DIR, "manifest.csv")
DECISIONS_PATH = os.path.join(RECHECK_DIR, "review_decisions.csv")

ORIGINAL_EXCLUDE_LIST = os.path.join(OUT_ROOT, "final_excluded_images.txt")
UPDATED_EXCLUDE_LIST = os.path.join(OUT_ROOT, "final_excluded_images_v2.txt")
RESTORED_IMAGES_LIST = os.path.join(OUT_ROOT, "restored_images_from_B_recheck.txt")

FOLDER_TO_CLASS = {"linear": "0", "alligator": "1"}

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
            if len(row) == 2 and row[1] not in ("None", ""):
                decisions[row[0]] = row[1]

print(f"재검수 대상: {len(manifest)}개")
print(f"이번에 판단 완료: {len(decisions)}개")

updates_by_file = defaultdict(dict)
restored_images = set()

for fname, label in decisions.items():
    if fname not in manifest:
        continue
    row = manifest[fname]
    line_idx = int(row["line_idx"])

    if label in FOLDER_TO_CLASS:
        updates_by_file[row["poly_label_path"]][line_idx] = FOLDER_TO_CLASS[label]
        restored_images.add(row["img_path"])

modified_file_count = 0
for poly_label_path, line_updates in updates_by_file.items():
    if not os.path.exists(poly_label_path):
        continue
    with open(poly_label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    changed = False
    for line_idx, new_class_id in line_updates.items():
        if line_idx >= len(lines):
            continue
        parts = lines[line_idx].strip().split()
        if not parts:
            continue
        if parts[0] != new_class_id:
            parts[0] = new_class_id
            lines[line_idx] = " ".join(parts) + "\n"
            changed = True

    if changed:
        with open(poly_label_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        modified_file_count += 1

print(f"\nclass id 반영: {modified_file_count}개 라벨 파일 수정됨")
print(f"복원 대상 이미지: {len(restored_images)}장")

with open(ORIGINAL_EXCLUDE_LIST, "r", encoding="utf-8") as f:
    original_excluded = set(line.strip() for line in f if line.strip())

updated_excluded = original_excluded - restored_images

with open(UPDATED_EXCLUDE_LIST, "w", encoding="utf-8") as f:
    for path in sorted(updated_excluded):
        f.write(path + "\n")

with open(RESTORED_IMAGES_LIST, "w", encoding="utf-8") as f:
    for path in sorted(restored_images):
        f.write(path + "\n")

print(f"\n기존 제외 목록: {len(original_excluded)}장")
print(f"복원되어 제외 목록에서 빠진 이미지: {len(restored_images)}장")
print(f"갱신된 제외 목록: {len(updated_excluded)}장 -> {UPDATED_EXCLUDE_LIST}")
print(f"복원 이미지 목록: {RESTORED_IMAGES_LIST}")
print("\n다음 단계: step11을 실행할 때 final_excluded_images.txt 대신")
print("final_excluded_images_v2.txt를 사용하도록 EXCLUSION_LISTS를 바꿔서 다시 clean 폴더를 생성하세요.")
