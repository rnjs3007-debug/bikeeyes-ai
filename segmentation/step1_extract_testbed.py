"""
1단계: crack 서브셋(class4_crack_20000_split_only4)에서 파일명 규칙으로
테스트베드 직접 촬영본(B)과 공공데이터(A)를 분리한다.

파일명 규칙:
- new_crack{N}.jpg                         -> 테스트베드 직접 촬영 원본 (B)
- raw_crack{N}.jpg                         -> 공공데이터 원본 (A)
- aug_crack4_{번호}_from_{new_crack{N} 또는 raw_crack{N}}.jpg -> 증강본 (원본 쪽으로 분류)

이 단계에서는 split을 새로 나누지 않는다.
원래 어느 split(train/val/test)에 있었는지와 원본 그룹(origin)을 CSV로 남겨두고,
실제 재분할은 step2에서 한다.

원본 폴더는 읽기만 한다. 결과는 OUT_ROOT 아래 _pool_testbed, _pool_public 에 복사된다.
"""

import os
import re
import csv
import glob
import shutil

SRC_ROOT = (
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road"
    r"\last_yolo_0704\use\class4_crack_20000_split_only4"
)
OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

POOL_B = os.path.join(OUT_ROOT, "_pool_testbed")
POOL_A = os.path.join(OUT_ROOT, "_pool_public")
POOL_INDEX_CSV = os.path.join(OUT_ROOT, "pool_index.csv")

SPLITS = ["train", "val", "test"]
IMG_EXTS = [".jpg", ".jpeg", ".png"]

ORIGIN_PATTERN = re.compile(r"(new_crack\d+|raw_crack\d+)")


def find_origin(stem):
    """
    파일명에서 원본 그룹 이름을 찾는다.
    aug_crack4_00012_from_new_crack0153 -> new_crack0153
    raw_crack05453                       -> raw_crack05453
    """
    match = ORIGIN_PATTERN.search(stem)
    if match is None:
        return None
    return match.group(1)


def copy_pair(img_path, label_path, dest_root):
    os.makedirs(os.path.join(dest_root, "images"), exist_ok=True)
    os.makedirs(os.path.join(dest_root, "labels"), exist_ok=True)
    shutil.copy2(img_path, os.path.join(dest_root, "images"))
    if os.path.exists(label_path):
        shutil.copy2(label_path, os.path.join(dest_root, "labels"))
    else:
        # 라벨이 없으면 빈 라벨로 만들어 짝을 맞춘다
        stem = os.path.splitext(os.path.basename(img_path))[0]
        open(os.path.join(dest_root, "labels", stem + ".txt"), "w", encoding="utf-8").close()


rows = []
count = {"B": 0, "A": 0, "unknown": 0}

for split in SPLITS:
    images_dir = os.path.join(SRC_ROOT, "images", split)
    labels_dir = os.path.join(SRC_ROOT, "labels", split)
    if not os.path.isdir(images_dir):
        print(f"[건너뜀] 폴더 없음: {images_dir}")
        continue

    img_paths = [p for p in glob.glob(os.path.join(images_dir, "*"))
                 if os.path.splitext(p)[1].lower() in IMG_EXTS]
    print(f"--- split: {split} ({len(img_paths)}장) ---")

    for img_path in sorted(img_paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, stem + ".txt")
        origin = find_origin(stem)

        if origin is None:
            count["unknown"] += 1
            print(f"[경고] 원본 규칙에 맞지 않는 파일명, 건너뜀: {stem}")
            continue

        if origin.startswith("new_crack"):
            source = "B"
            copy_pair(img_path, label_path, POOL_B)
        else:
            source = "A"
            copy_pair(img_path, label_path, POOL_A)

        count[source] += 1
        rows.append({
            "file_stem": stem,
            "image_name": os.path.basename(img_path),
            "source": source,
            "origin": origin,
            "is_augmented": int(stem.startswith("aug_")),
            "original_split": split,
        })

with open(POOL_INDEX_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["file_stem", "image_name", "source", "origin",
                                           "is_augmented", "original_split"])
    writer.writeheader()
    writer.writerows(rows)

groups_b = {r["origin"] for r in rows if r["source"] == "B"}
groups_a = {r["origin"] for r in rows if r["source"] == "A"}

print("\n===== 분리 결과 =====")
print(f"B (테스트베드 직접 촬영): {count['B']}장 / 원본 그룹 {len(groups_b)}개")
print(f"A (공공데이터):          {count['A']}장 / 원본 그룹 {len(groups_a)}개")
print(f"규칙 불일치로 건너뜀:     {count['unknown']}장")
print(f"인덱스 저장: {POOL_INDEX_CSV}")
print("\n다음 단계: step2_split_and_organize.py (B는 원본 그룹 단위 재분할, A는 기존 split 유지)")
