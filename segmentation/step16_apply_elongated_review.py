"""
_elongated_review 폴더의 review_decisions.csv를 읽어서 라벨 파일에 반영한다.
(elongated_normal_list.txt, 1,147개 대상)

- 이 항목들은 원래 class id 0(선형)으로 그대로 있던 것들이다.
- "선형" 확인 -> 변경 없음 (이미 0)
- "거북등" 확인 -> class id를 1로 변경
- "제외" 확인 -> 이미지 전체를 제외 목록에 추가
- 미분류(검토 안 함) -> 이번엔 "그대로 둔다"(기존 class 0 유지). 이 목록은 애초에
  "정상으로 추정"된 항목이라 미검수분까지 제외하지 않는다 (전수 검수의 목적이
  "혹시 모를 예외를 spot-check"하는 것이므로).
"""

import os
import csv
from collections import defaultdict

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
REVIEW_DIR = os.path.join(OUT_ROOT, "_elongated_review")
MANIFEST_PATH = os.path.join(REVIEW_DIR, "manifest.csv")
DECISIONS_PATH = os.path.join(REVIEW_DIR, "review_decisions.csv")

FINAL_EXCLUDE_ELONGATED_PATH = os.path.join(OUT_ROOT, "final_excluded_images_elongated.txt")

FOLDER_TO_CLASS = {
    "linear": "0",
    "alligator": "1",
}
EXCLUDE_LABEL = "exclude"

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

not_reviewed = [fname for fname in manifest if fname not in decisions]

print(f"전체 검토 대상: {len(manifest)}개")
print(f"분류 완료: {len(decisions)}개")
print(f"미분류(그대로 유지): {len(not_reviewed)}개")

updates_by_file = defaultdict(dict)
excluded_images = set()

for fname, label in decisions.items():
    if fname not in manifest:
        continue
    row = manifest[fname]
    line_idx = int(row["line_idx"])

    if label in FOLDER_TO_CLASS:
        new_class_id = FOLDER_TO_CLASS[label]
        updates_by_file[row["poly_label_path"]][line_idx] = new_class_id
    elif label == EXCLUDE_LABEL:
        excluded_images.add(row["img_path"])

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

print(f"\nclass id 변경 반영: {modified_file_count}개 라벨 파일 수정됨")

with open(FINAL_EXCLUDE_ELONGATED_PATH, "w", encoding="utf-8") as f:
    for img_path in sorted(excluded_images):
        f.write(img_path + "\n")

print(f"제외 대상 이미지(elongated 중 실제 오류로 확인됨): {len(excluded_images)}장")
print(f"제외 목록 저장: {FINAL_EXCLUDE_ELONGATED_PATH}")
print("\n이 파일도 final_excluded_images.txt와 함께 최종 clean 데이터셋 제외 목록에 합쳐서 사용하세요.")
