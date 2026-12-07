"""
병합 전 데이터 검증 스크립트
1. 각 소스 폴더별 이미지/라벨 개수 확인
2. 이미지-라벨 매칭 여부 확인 (라벨 없는 이미지, 이미지 없는 고아 라벨)
3. 서로 다른 소스 간 파일명 중복 확인
4. 라벨 파일 내용(빈 파일, 형식 오류) 확인

사용법:
    python validate_before_merge.py
"""

import os
import glob

IMG_EXTS = (".jpg", ".jpeg", ".png")

# 기존(old) 데이터: select\train, select\val 구조
OLD_SOURCES = {
    "old_manhole": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\0_manhole\select",
    "old_pothole": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\1_pothole\select",
    "old_flood_area": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\2_flood_area\select",
    "old_bollard": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\3_bollard\select",
    "old_crack": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\4_crack\select",
}

# 신규(new) 데이터: select\images, select\labels 구조 (train/val 미분리)
NEW_SOURCES = {
    "new_manhole": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\0_manhole\select",
    "new_pothole": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\1_pothole\select",
    "new_bollard": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\3_bollard\select",
    "new_crack": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\4_crack\select",
    "new_negative1": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_1\select",
    "new_negative2": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_2\select",
}


def list_stems(folder, exts):
    """확장자 무관하게 파일명(확장자 제외) 집합 반환"""
    stems = set()
    detail = {}
    if not os.path.exists(folder):
        return stems, detail
    for ext in exts:
        for f in glob.glob(os.path.join(folder, "*" + ext)) + glob.glob(os.path.join(folder, "*" + ext.upper())):
            stem = os.path.splitext(os.path.basename(f))[0]
            stems.add(stem)
            detail[stem] = f
    return stems, detail


def check_pair_folder(name, img_dir, lbl_dir, require_label=True):
    """단일 images/labels 폴더 쌍 검증"""
    img_stems, img_detail = list_stems(img_dir, IMG_EXTS)
    lbl_stems, lbl_detail = list_stems(lbl_dir, (".txt",))

    n_img = len(img_stems)
    n_lbl = len(lbl_stems)

    missing_label = img_stems - lbl_stems
    orphan_label = lbl_stems - img_stems

    print(f"  [{name}]")
    print(f"    images: {n_img}장, labels: {n_lbl}개")
    if missing_label:
        print(f"    ⚠ 라벨 없는 이미지: {len(missing_label)}개  예) {list(missing_label)[:3]}")
    if orphan_label:
        print(f"    ⚠ 이미지 없는 고아 라벨: {len(orphan_label)}개  예) {list(orphan_label)[:3]}")
    if not missing_label and not orphan_label:
        print(f"    ✔ 이미지-라벨 완전히 매칭됨")

    return img_stems


def check_empty_labels(name, lbl_dir):
    """라벨 파일이 존재하지만 내용이 비어있거나 형식이 이상한 경우 체크"""
    if not os.path.exists(lbl_dir):
        return
    empty_count = 0
    malformed_count = 0
    for f in glob.glob(os.path.join(lbl_dir, "*.txt")):
        with open(f, "r") as fp:
            lines = [l.strip() for l in fp.readlines() if l.strip()]
        if len(lines) == 0:
            empty_count += 1
        else:
            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    malformed_count += 1
                    break
    if empty_count:
        print(f"    ⚠ 내용 빈 라벨 파일: {empty_count}개")
    if malformed_count:
        print(f"    ⚠ 형식 이상한 라벨 파일: {malformed_count}개")


def main():
    all_stems_by_source = {}

    print("=" * 60)
    print("[1] 기존(old) 데이터 검증 (train/val 각각)")
    print("=" * 60)
    for name, base_path in OLD_SOURCES.items():
        for split in ("train", "val"):
            img_dir = os.path.join(base_path, split, "images")
            lbl_dir = os.path.join(base_path, split, "labels")
            full_name = f"{name}_{split}"
            if not os.path.exists(img_dir):
                print(f"  [{full_name}] 폴더 없음: {img_dir}")
                continue
            stems = check_pair_folder(full_name, img_dir, lbl_dir)
            check_empty_labels(full_name, lbl_dir)
            all_stems_by_source[full_name] = stems
        print()

    print("=" * 60)
    print("[2] 신규(new) 데이터 검증")
    print("=" * 60)
    for name, base_path in NEW_SOURCES.items():
        img_dir = os.path.join(base_path, "images")
        lbl_dir = os.path.join(base_path, "labels")
        require_label = "negative" not in name
        if not os.path.exists(img_dir):
            print(f"  [{name}] 폴더 없음: {img_dir}")
            continue
        stems = check_pair_folder(name, img_dir, lbl_dir, require_label=require_label)
        check_empty_labels(name, lbl_dir)
        all_stems_by_source[name] = stems
        print()

    print("=" * 60)
    print("[3] 소스 간 파일명 중복 확인")
    print("=" * 60)
    source_names = list(all_stems_by_source.keys())
    dup_found = False
    for i in range(len(source_names)):
        for j in range(i + 1, len(source_names)):
            name_a, name_b = source_names[i], source_names[j]
            overlap = all_stems_by_source[name_a] & all_stems_by_source[name_b]
            if overlap:
                dup_found = True
                print(f"  ⚠ 중복 발견: [{name_a}] <-> [{name_b}]  {len(overlap)}개  예) {list(overlap)[:3]}")
    if not dup_found:
        print("  ✔ 소스 간 파일명 중복 없음")

    print("\n" + "=" * 60)
    print("[4] 소스별 최종 개수 요약")
    print("=" * 60)
    total = 0
    for name, stems in all_stems_by_source.items():
        print(f"  {name}: {len(stems)}장")
        total += len(stems)
    print(f"\n  전체 합계: {total}장")


if __name__ == "__main__":
    main()
