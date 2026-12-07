"""
11단계 (최종): 검수를 마친 최종 제외 목록(final_excluded_images.txt,
final_excluded_images_elongated.txt)에 포함된 이미지는 제외하고,
나머지 이미지+라벨만 새 "_clean" 폴더에 복사한다.

소스는 이미 촬영 관점 필터링을 마친 source_A_only4_base_viewpoint_filtered와
source_B_testbed_real을 사용한다 (원본 source_A_only4_base가 아님).

원본 폴더는 절대 건드리지 않는다.
결과는 source_A_only4_base_viewpoint_filtered_clean, source_B_testbed_real_clean 에 새로 생성된다.
"""

import os
import glob
import shutil

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

SOURCE_ROOTS = [
    os.path.join(OUT_ROOT, "source_A_only4_base_viewpoint_filtered"),
    os.path.join(OUT_ROOT, "source_B_testbed_real"),
]

EXCLUSION_LISTS = [
    os.path.join(OUT_ROOT, "final_excluded_images_v2.txt"),
    os.path.join(OUT_ROOT, "final_excluded_images_elongated.txt"),
]

IMG_EXTS = [".jpg", ".jpeg", ".png"]


def load_excluded_images(list_paths):
    excluded = set()
    for list_path in list_paths:
        if not os.path.exists(list_path):
            print(f"[경고] 목록 파일 없음, 건너뜀: {list_path}")
            continue
        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                img_path = line.split("\t")[0]
                excluded.add(os.path.normpath(img_path))
    return excluded


def find_splits(source_root):
    """source_root 바로 아래에서 'images' 폴더를 가진 하위 폴더를 전부 split으로 인식"""
    splits = []
    for entry in os.listdir(source_root):
        candidate = os.path.join(source_root, entry)
        if os.path.isdir(candidate) and os.path.isdir(os.path.join(candidate, "images")):
            splits.append(entry)
    return splits


def copy_if_exists(src_path, dst_dir):
    if os.path.exists(src_path):
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src_path, dst_dir)
        return True
    return False


excluded_images = load_excluded_images(EXCLUSION_LISTS)
print(f"제외 대상 이미지 수(중복 제거): {len(excluded_images)}장\n")

total_kept = 0
total_excluded = 0

for source_root in SOURCE_ROOTS:
    dest_root = source_root + "_clean"
    splits = find_splits(source_root)
    print(f"===== {source_root} -> {dest_root} =====")

    for split in splits:
        images_dir = os.path.join(source_root, split, "images")
        labels_dir = os.path.join(source_root, split, "labels")
        labels_poly_dir = os.path.join(source_root, split, "labels_polygon")

        dest_images_dir = os.path.join(dest_root, split, "images")
        dest_labels_dir = os.path.join(dest_root, split, "labels")
        dest_labels_poly_dir = os.path.join(dest_root, split, "labels_polygon")

        kept = 0
        excluded_count = 0

        for img_path in glob.glob(os.path.join(images_dir, "*")):
            stem, ext = os.path.splitext(os.path.basename(img_path))
            if ext.lower() not in IMG_EXTS:
                continue

            norm_path = os.path.normpath(img_path)
            if norm_path in excluded_images:
                excluded_count += 1
                continue

            copy_if_exists(img_path, dest_images_dir)
            copy_if_exists(os.path.join(labels_dir, stem + ".txt"), dest_labels_dir)
            copy_if_exists(os.path.join(labels_poly_dir, stem + ".txt"), dest_labels_poly_dir)
            kept += 1

        print(f"  split '{split}': 유지 {kept}장 / 제외 {excluded_count}장")
        total_kept += kept
        total_excluded += excluded_count

print(f"\n전체 완료: 유지 {total_kept}장 / 제외 {total_excluded}장")
print("원본 폴더는 전혀 변경되지 않았고, 결과는 각각 '_clean'이 붙은 새 폴더에 저장되었습니다.")
