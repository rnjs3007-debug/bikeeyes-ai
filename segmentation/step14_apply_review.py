"""
14단계 (CSV 기반): review_gui.py로 만든 review_decisions.csv를 읽어서
실제 라벨 파일(labels_polygon)에 반영한다.

- "linear" 로 분류된 항목    -> 해당 줄의 class id를 0(선형 crack)으로 설정
- "alligator" 로 분류된 항목 -> 해당 줄의 class id를 1(거북등)으로 설정
- "exclude" 로 분류된 항목   -> 그 인스턴스가 포함된 이미지 전체를 제외 대상으로 기록
                              (라벨 일부만 지우면 위험하므로 이미지 세트 전체를 제외)
- None(미분류)인 항목        -> 건드리지 않음 (기존 class id 유지)

실행 전 labels_polygon 폴더를 통째로 백업해두는 것을 권장한다.
"""

import os
import csv
from collections import defaultdict

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
COMPARE_DIR = os.path.join(OUT_ROOT, "_bbox_vs_polygon_compare")
MANIFEST_PATH = os.path.join(COMPARE_DIR, "manifest.csv")
DECISIONS_PATH = os.path.join(COMPARE_DIR, "review_decisions.csv")

FOLDER_TO_CLASS = {
    "linear": "0",
    "alligator": "1",
}
EXCLUDE_LABEL = "exclude"

# 미분류(검토 안 한) 항목을 어떻게 처리할지:
#   "keep_as_is" -> 기존 class id 그대로 두고 건드리지 않음
#   "exclude"    -> 확인 안 됐으니 안전하게 이미지 전체를 제외 처리
UNREVIEWED_ACTION = "exclude"

FINAL_EXCLUDE_IMAGES_PATH = os.path.join(OUT_ROOT, "final_excluded_images.txt")

# ---------- manifest 로드 ----------
manifest = {}
with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        manifest[row["review_filename"]] = row

# ---------- decisions 로드 ----------
decisions = {}
if os.path.exists(DECISIONS_PATH):
    with open(DECISIONS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) == 2 and row[1] != "None" and row[1] != "":
                decisions[row[0]] = row[1]

not_reviewed = [fname for fname in manifest if fname not in decisions]

print(f"전체 검토 대상: {len(manifest)}개")
print(f"분류 완료: {len(decisions)}개")
print(f"미분류: {len(not_reviewed)}개 (처리 방식: {UNREVIEWED_ACTION})")

# ---------- class id 변경 적용 ----------
updates_by_file = defaultdict(dict)  # poly_label_path -> {line_idx: new_class_id}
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

if UNREVIEWED_ACTION == "exclude":
    for fname in not_reviewed:
        row = manifest[fname]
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

print(f"\nclass id 반영 완료: {modified_file_count}개 라벨 파일 수정됨")

with open(FINAL_EXCLUDE_IMAGES_PATH, "w", encoding="utf-8") as f:
    for img_path in sorted(excluded_images):
        f.write(img_path + "\n")

print(f"제외 대상 이미지: {len(excluded_images)}장")
print(f"제외 목록 저장: {FINAL_EXCLUDE_IMAGES_PATH}")

if not_reviewed and UNREVIEWED_ACTION == "keep_as_is":
    print(f"\n[알림] 아직 분류 안 된 항목이 {len(not_reviewed)}개 남아있습니다.")
    print("이 항목들은 라벨이 그대로 유지되며, review_gui.py에서 계속 분류 후 이 스크립트를 다시 실행하면 됩니다.")
elif not_reviewed and UNREVIEWED_ACTION == "exclude":
    print(f"\n미분류 {len(not_reviewed)}개 항목도 안전하게 제외 목록에 포함되었습니다.")

print("\n다음 단계: final_excluded_images.txt를 exclusion 목록에 추가해서 최종 clean 데이터셋을 만드세요.")
