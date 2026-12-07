"""
4단계: crack 단일 클래스용 data.yaml 생성 (초기 버전)

- source_A_only4_base   : train / val / test
- source_B_testbed_real : train / val / test_holdout

이후 클래스를 linear / alligator 2개로 재정의한 뒤에는
step17_prepare_for_training.py 가 clean 폴더에 nc=2 data.yaml을 새로 만든다.
"""

import os

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"

DATASETS = {
    os.path.join(OUT_ROOT, "source_A_only4_base"): {
        "train": "train", "val": "val", "test": "test",
    },
    os.path.join(OUT_ROOT, "source_B_testbed_real"): {
        "train": "train", "val": "val", "test": "test_holdout",
    },
}

NC = 1
NAMES = ["crack"]

for root, split_map in DATASETS.items():
    if not os.path.isdir(root):
        print(f"[건너뜀] 폴더 없음: {root}")
        continue

    missing = [s for s in split_map.values() if not os.path.isdir(os.path.join(root, s, "images"))]
    if missing:
        print(f"[경고] {root} 에 없는 split: {missing}")

    content = (
        f"path: {root.replace(os.sep, '/')}\n"
        f"train: {split_map['train']}/images\n"
        f"val: {split_map['val']}/images\n"
        f"test: {split_map['test']}/images\n"
        f"nc: {NC}\n"
        f"names: {NAMES}\n"
    )
    yaml_path = os.path.join(root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"data.yaml 생성: {yaml_path}")
    print(content)
