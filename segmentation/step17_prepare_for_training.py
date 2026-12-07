"""
17단계: 학습 준비 마무리
1. 각 clean 폴더의 각 split에서, 기존 bbox 라벨(labels)을 labels_bbox_backup으로 이름 변경(보존)
   그 다음 labels_polygon 내용을 labels로 복사 (YOLO가 기본적으로 'labels' 폴더를 찾으므로)
2. 각 clean 폴더 루트에 data.yaml 생성 (nc=2, names=['linear','alligator'])

원본(_clean이 안 붙은 폴더)은 건드리지 않는다.
"""

import os
import shutil

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

# (경로, {용도: split_폴더명}) - test 용도로 쓸 split 폴더가 서로 다름
DATASETS = {
    os.path.join(OUT_ROOT, "source_A_only4_base_viewpoint_filtered_clean"): {
        "train": "train", "val": "val", "test": "test"
    },
    os.path.join(OUT_ROOT, "source_B_testbed_real_clean"): {
        "train": "train", "val": "val", "test": "test_holdout_raw_only"
    },
}

NC = 2
NAMES = ["linear", "alligator"]


def find_all_splits(root):
    """root 바로 아래에서 'images' 폴더를 가진 하위 폴더를 전부 찾는다."""
    splits = []
    for entry in os.listdir(root):
        candidate = os.path.join(root, entry)
        if os.path.isdir(candidate) and os.path.isdir(os.path.join(candidate, "images")):
            splits.append(entry)
    return splits


for root, split_map in DATASETS.items():
    print(f"===== {root} =====")
    splits = find_all_splits(root)

    for split in splits:
        split_dir = os.path.join(root, split)
        labels_dir = os.path.join(split_dir, "labels")
        labels_poly_dir = os.path.join(split_dir, "labels_polygon")
        labels_backup_dir = os.path.join(split_dir, "labels_bbox_backup")

        if not os.path.isdir(labels_poly_dir):
            print(f"  [건너뜀] labels_polygon 없음: {split}")
            continue

        # 1) 기존 bbox 라벨을 백업 이름으로 변경 (이미 백업되어 있으면 건너뜀)
        if os.path.isdir(labels_dir) and not os.path.isdir(labels_backup_dir):
            os.rename(labels_dir, labels_backup_dir)
            print(f"  {split}: labels -> labels_bbox_backup 으로 이름 변경")
        elif os.path.isdir(labels_backup_dir):
            print(f"  {split}: labels_bbox_backup 이미 존재, 건너뜀")

        # 2) labels_polygon 내용을 labels로 복사 (새로 생성)
        if os.path.isdir(labels_dir):
            # 이미 labels가 있다면(백업 안 됐던 경우 등) 지우고 다시 생성
            shutil.rmtree(labels_dir)
        shutil.copytree(labels_poly_dir, labels_dir)
        print(f"  {split}: labels_polygon -> labels 로 복사 완료 ({len(os.listdir(labels_dir))}개 파일)")

    # 3) data.yaml 생성
    yaml_path = os.path.join(root, "data.yaml")
    content = (
        f"train: {split_map['train']}/images\n"
        f"val: {split_map['val']}/images\n"
        f"test: {split_map['test']}/images\n"
        f"nc: {NC}\n"
        f"names: {NAMES}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  data.yaml 생성: {yaml_path}")
    print(content)

print("\n완료. 각 clean 폴더 안에서 'labels' 폴더가 이제 최종 폴리곤 라벨(class 0/1)을 가리킵니다.")
print("원본 bbox 라벨은 각 split의 'labels_bbox_backup' 폴더에 그대로 보존되어 있습니다.")
