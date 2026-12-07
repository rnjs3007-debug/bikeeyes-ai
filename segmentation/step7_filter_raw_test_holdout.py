"""
7단계: test_holdout 에서 증강본을 빼고 원본(raw)만 골라 최종 평가 전용 split을 만든다.

test_holdout 은 원본 그룹 단위로 나눴기 때문에 train과 겹치지는 않지만,
안에는 좌우반전·밝기 변경 같은 증강본(aug_...)이 섞여 있다.
최종 점수는 실제 폰 카메라로 찍은 사진으로만 매겨야 하므로
new_crack{N} 원본 파일만 test_holdout_raw_only 로 복사한다.

복사 대상: images, labels(bbox), labels_polygon(step6 결과, 있으면)
원본 test_holdout 은 건드리지 않는다.
"""

import os
import glob
import shutil

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
SRC_SPLIT = os.path.join(OUT_ROOT, "source_B_testbed_real", "test_holdout")
DST_SPLIT = os.path.join(OUT_ROOT, "source_B_testbed_real", "test_holdout_raw_only")

LABEL_SUBDIRS = ["labels", "labels_polygon"]
IMG_EXTS = [".jpg", ".jpeg", ".png"]


def is_raw(stem):
    return stem.startswith("new_crack") and not stem.startswith("aug_")


images_dir = os.path.join(SRC_SPLIT, "images")
img_paths = [p for p in glob.glob(os.path.join(images_dir, "*"))
             if os.path.splitext(p)[1].lower() in IMG_EXTS]

os.makedirs(os.path.join(DST_SPLIT, "images"), exist_ok=True)

raw_count = 0
aug_count = 0
copied_labels = {sub: 0 for sub in LABEL_SUBDIRS}

for img_path in sorted(img_paths):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    if not is_raw(stem):
        aug_count += 1
        continue

    shutil.copy2(img_path, os.path.join(DST_SPLIT, "images"))
    for sub in LABEL_SUBDIRS:
        src_lbl = os.path.join(SRC_SPLIT, sub, stem + ".txt")
        if os.path.exists(src_lbl):
            os.makedirs(os.path.join(DST_SPLIT, sub), exist_ok=True)
            shutil.copy2(src_lbl, os.path.join(DST_SPLIT, sub))
            copied_labels[sub] += 1
    raw_count += 1

print(f"test_holdout 전체: {len(img_paths)}장")
print(f"  원본(raw)  -> test_holdout_raw_only 복사: {raw_count}장")
print(f"  증강본     -> 제외: {aug_count}장")
for sub, n in copied_labels.items():
    print(f"  {sub} 복사: {n}개")
print(f"저장 위치: {DST_SPLIT}")
print("\n이 split은 학습·검증에 절대 쓰지 않고 최종 평가에만 사용한다.")
