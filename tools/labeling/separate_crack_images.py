"""
finetune_5class_20000_each_testbed_refactored 에서
- class 4(crack) 라벨이 하나라도 포함된 이미지+라벨 -> 통째로 별도 폴더(excluded_crack_images)로 분리
- class 4가 전혀 없는 이미지+라벨 -> 4클래스 학습용 폴더(finetune_4class_no_crack)로 복사

원본 폴더는 절대 건드리지 않는다(복사만 함).
"""

import os
import glob
import shutil

SOURCE_ROOT = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\finetune_5class_20000_each_testbed_refactored"
DEST_4CLASS_ROOT = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\finetune_4class_no_crack"
DEST_EXCLUDED_ROOT = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\excluded_crack_images"

SPLITS = ["train", "val", "test"]
IMG_EXTS = [".jpg", ".jpeg", ".png"]
CRACK_CLASS_ID = "4"

total_images = 0
total_kept = 0
total_excluded = 0

for split in SPLITS:
    images_dir = os.path.join(SOURCE_ROOT, "images", split)
    labels_dir = os.path.join(SOURCE_ROOT, "labels", split)

    if not os.path.isdir(images_dir):
        print(f"[건너뜀] 폴더 없음: {images_dir}")
        continue

    dest_4class_images = os.path.join(DEST_4CLASS_ROOT, "images", split)
    dest_4class_labels = os.path.join(DEST_4CLASS_ROOT, "labels", split)
    dest_excluded_images = os.path.join(DEST_EXCLUDED_ROOT, "images", split)
    dest_excluded_labels = os.path.join(DEST_EXCLUDED_ROOT, "labels", split)

    for d in [dest_4class_images, dest_4class_labels, dest_excluded_images, dest_excluded_labels]:
        os.makedirs(d, exist_ok=True)

    split_kept = 0
    split_excluded = 0

    for img_path in glob.glob(os.path.join(images_dir, "*")):
        stem, ext = os.path.splitext(os.path.basename(img_path))
        if ext.lower() not in IMG_EXTS:
            continue

        lbl_path = os.path.join(labels_dir, stem + ".txt")

        has_crack = False
        if os.path.exists(lbl_path):
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]
            for line in lines:
                cls_id = line.split()[0]
                if cls_id == CRACK_CLASS_ID:
                    has_crack = True
                    break

        if has_crack:
            shutil.copy2(img_path, dest_excluded_images)
            if os.path.exists(lbl_path):
                shutil.copy2(lbl_path, dest_excluded_labels)
            split_excluded += 1
        else:
            shutil.copy2(img_path, dest_4class_images)
            if os.path.exists(lbl_path):
                shutil.copy2(lbl_path, dest_4class_labels)
            else:
                open(os.path.join(dest_4class_labels, stem + ".txt"), "w").close()
            split_kept += 1

        total_images += 1

    print(f"split '{split}': 유지(crack 없음) {split_kept}장 / 제외(crack 있음) {split_excluded}장")
    total_kept += split_kept
    total_excluded += split_excluded

print(f"\n전체 이미지: {total_images}장")
print(f"4클래스 학습용으로 유지: {total_kept}장 -> {DEST_4CLASS_ROOT}")
print(f"crack 포함되어 제외: {total_excluded}장 -> {DEST_EXCLUDED_ROOT}")
print("\n원본 폴더는 전혀 변경되지 않았습니다.")
print("다음 단계: finetune_4class_no_crack 안에 nc=4, names=4개짜리 data.yaml을 만들어야 합니다.")
