r"""
최종 파인튜닝 데이터셋 병합 스크립트
- 기존(old) 5클래스 리플레이 데이터: 이미 train/val로 나뉘어 있음 -> 그대로 복사
- 신규(new) 데이터: train/val 미분리 -> 비율에 따라 자동 분할 후 복사
- negative1, negative2: val 없이 전부 train으로 복사
- 결과물: D:\Hanium_Bike_AI\finetune_v1\images\{train,val}, labels\{train,val}, data.yaml

실행 전 확인:
  - 아래 OLD_SOURCES / NEW_SOURCES 경로가 실제와 일치하는지
  - 클래스 인덱스(0~4) 순서가 기존 학습 때와 동일한지 (data.yaml names 순서 확인)

사용법:
    python merge_finetune_dataset.py
"""

import os
import glob
import shutil
import random

# ── 경로 설정 ──────────────────────────────────────────
OUTPUT_ROOT = r"D:\Hanium_Bike_AI\finetune_v1"

CLASS_NAMES = ["manhole", "pothole", "flood_area", "bollard", "crack"]

# 기존(old) 데이터: 이미 select\train, select\val 로 나뉘어 있음
OLD_SOURCES = {
    0: r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\0_manhole\select",
    1: r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\1_pothole\select",
    2: r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\2_flood_area\select",
    3: r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\3_bollard\select",
    4: r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\YOLO_640_5class_final_class_sorted\4_crack\select",
}

# 신규(new) 데이터: select\images, select\labels 구조, train/val 미분리
# val_ratio: 0이면 전부 train (negative1, negative2)
NEW_SOURCES = {
    0: {"path": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\0_manhole\select", "val_ratio": 0.11},
    1: {"path": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\1_pothole\select", "val_ratio": 0.11},
    3: {"path": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\3_bollard\select", "val_ratio": 0.11},
    4: {"path": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\4_crack\select", "val_ratio": 0.245},
}

# negative는 클래스 라벨이 없는 배경 이미지 -> train에만 포함
NEW_NEGATIVE_SOURCES = {
    "negative1": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_1\select",
    "negative2": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_2\select",
}

RANDOM_SEED = 42
IMG_EXTS = (".jpg", ".jpeg", ".png")
# ─────────────────────────────────────────────────────

random.seed(RANDOM_SEED)


def ensure_dirs():
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUTPUT_ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_ROOT, "labels", split), exist_ok=True)


def list_images(folder):
    """Windows는 파일시스템이 대소문자를 구분하지 않으므로,
    소문자/대문자 확장자를 따로 검색하면 같은 파일이 중복으로 잡힌다.
    os.path.normcase로 정규화한 뒤 set으로 중복 제거."""
    seen = {}
    for ext in IMG_EXTS:
        for f in glob.glob(os.path.join(folder, "*" + ext)) + glob.glob(os.path.join(folder, "*" + ext.upper())):
            key = os.path.normcase(os.path.abspath(f))
            seen[key] = f
    return sorted(seen.values())


def copy_pair(img_path, label_dir, split, prefix, counters, require_label=True):
    """이미지 하나와 대응 라벨을 최종 폴더로 복사. 파일명 충돌 방지를 위해 prefix 부여."""
    base = os.path.splitext(os.path.basename(img_path))[0]
    ext = os.path.splitext(img_path)[1]
    label_path = os.path.join(label_dir, base + ".txt")

    if require_label and not os.path.exists(label_path):
        counters["missing_label"] += 1
        return False

    new_name = f"{prefix}_{base}"
    out_img = os.path.join(OUTPUT_ROOT, "images", split, new_name + ext)
    shutil.copy2(img_path, out_img)

    if os.path.exists(label_path):
        out_lbl = os.path.join(OUTPUT_ROOT, "labels", split, new_name + ".txt")
        shutil.copy2(label_path, out_lbl)
    else:
        # negative 이미지: 빈 라벨 파일 생성 (YOLO는 배경으로 인식)
        out_lbl = os.path.join(OUTPUT_ROOT, "labels", split, new_name + ".txt")
        open(out_lbl, "w").close()

    counters[split] += 1
    return True


def process_old_source(class_id, base_path, counters):
    """이미 train/val로 나뉜 기존 데이터 복사"""
    class_name = CLASS_NAMES[class_id]
    for split in ("train", "val"):
        img_dir = os.path.join(base_path, split, "images")
        lbl_dir = os.path.join(base_path, split, "labels")

        if not os.path.exists(img_dir):
            print(f"  [old:{class_name}] {split} 폴더 없음 -> 건너뜀: {img_dir}")
            continue

        images = list_images(img_dir)
        prefix = f"old_{class_name}"
        n_copied = 0
        for img_path in images:
            if copy_pair(img_path, lbl_dir, split, prefix, counters):
                n_copied += 1
        print(f"  [old:{class_name}] {split}: {n_copied}장 복사 (라벨 없어 제외: {counters['missing_label']})")
        counters["missing_label"] = 0


def process_new_source(class_id, config, counters):
    """train/val 미분리 신규 데이터를 비율대로 분할 후 복사"""
    class_name = CLASS_NAMES[class_id]
    base_path = config["path"]
    val_ratio = config["val_ratio"]

    img_dir = os.path.join(base_path, "images")
    lbl_dir = os.path.join(base_path, "labels")

    if not os.path.exists(img_dir):
        print(f"  [new:{class_name}] 폴더 없음 -> 건너뜀: {img_dir}")
        return

    images = list_images(img_dir)
    if not images:
        print(f"  [new:{class_name}] 이미지 없음 -> 건너뜀")
        return

    random.shuffle(images)
    n_val = max(1, int(len(images) * val_ratio)) if len(images) > 0 else 0
    val_images = images[:n_val]
    train_images = images[n_val:]

    prefix = f"new_{class_name}"
    n_train, n_val_copied = 0, 0
    for img_path in train_images:
        if copy_pair(img_path, lbl_dir, "train", prefix, counters):
            n_train += 1
    for img_path in val_images:
        if copy_pair(img_path, lbl_dir, "val", prefix, counters):
            n_val_copied += 1

    print(f"  [new:{class_name}] train: {n_train}장, val: {n_val_copied}장 "
          f"(라벨 없어 제외: {counters['missing_label']})")
    counters["missing_label"] = 0


def process_negative_source(name, base_path, counters):
    """negative1, negative2: 전부 train으로, 라벨 없어도 빈 라벨 생성"""
    img_dir = os.path.join(base_path, "images")
    lbl_dir = os.path.join(base_path, "labels")

    if not os.path.exists(img_dir):
        print(f"  [{name}] 폴더 없음 -> 건너뜀: {img_dir}")
        return

    images = list_images(img_dir)
    prefix = name
    n_copied = 0
    for img_path in images:
        if copy_pair(img_path, lbl_dir, "train", prefix, counters, require_label=False):
            n_copied += 1
    print(f"  [{name}] train: {n_copied}장 (배경 이미지, 빈 라벨 생성)")


def write_data_yaml():
    yaml_content = f"""path: {OUTPUT_ROOT}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    yaml_path = os.path.join(OUTPUT_ROOT, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"\ndata.yaml 생성 완료: {yaml_path}")


def count_final():
    print("\n===== 최종 결과 =====")
    for split in ("train", "val"):
        img_dir = os.path.join(OUTPUT_ROOT, "images", split)
        n = len(list_images(img_dir))
        print(f"  {split}: {n}장")


def main():
    print("병합 시작...\n")
    ensure_dirs()

    counters = {"train": 0, "val": 0, "missing_label": 0}

    print("[1] 기존(old) 데이터 복사 (이미 train/val 분리됨)")
    for class_id, base_path in OLD_SOURCES.items():
        process_old_source(class_id, base_path, counters)

    print("\n[2] 신규(new) 데이터 복사 (비율 분할)")
    for class_id, config in NEW_SOURCES.items():
        process_new_source(class_id, config, counters)

    print("\n[3] Negative 데이터 복사 (train 전용)")
    for name, base_path in NEW_NEGATIVE_SOURCES.items():
        process_negative_source(name, base_path, counters)

    write_data_yaml()
    count_final()

    print("\n완료. YOLO 학습 시 data.yaml 경로를 지정하세요:")
    print(f'  data="{os.path.join(OUTPUT_ROOT, "data.yaml")}"')


if __name__ == "__main__":
    main()
