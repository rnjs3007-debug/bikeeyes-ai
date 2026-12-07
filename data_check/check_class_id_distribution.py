from pathlib import Path
from collections import Counter

TARGETS = {
    # 기존 crack split
    "crack_split_train": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split\labels\train"),
    "crack_split_val": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split\labels\val"),
    "crack_split_test": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split\labels\test"),

    # 새로 만든 only4 crack split
    "only4_train": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split_only4\labels\train"),
    "only4_val": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split_only4\labels\val"),
    "only4_test": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\class4_crack_20000_split_only4\labels\test"),

    # 최종 학습 데이터셋
    "final_train": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\finetune_5class_20000_each_testbed_refactored\labels\train"),
    "final_val": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\finetune_5class_20000_each_testbed_refactored\labels\val"),
    "final_test": Path(r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\finetune_5class_20000_each_testbed_refactored\labels\test"),
}

def read_label(path: Path):
    try:
        text = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp949").strip()

    if not text:
        return []

    class_ids = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 1:
            try:
                class_ids.append(int(parts[0]))
            except ValueError:
                pass

    return class_ids

def check_folder(name, labels_dir):
    counter = Counter()
    empty_count = 0
    txt_count = 0

    if not labels_dir.exists():
        print(f"[ERROR] 폴더 없음: {labels_dir}")
        return

    for txt_path in labels_dir.glob("*.txt"):
        txt_count += 1
        class_ids = read_label(txt_path)

        if not class_ids:
            empty_count += 1
            continue

        for cid in class_ids:
            counter[cid] += 1

    print("=" * 80)
    print(f"[{name}]")
    print(f"폴더: {labels_dir}")
    print(f"txt 파일 수: {txt_count}")
    print(f"빈 txt 수: {empty_count}")
    print(f"class id 분포: {dict(sorted(counter.items()))}")

def main():
    for name, labels_dir in TARGETS.items():
        check_folder(name, labels_dir)

if __name__ == "__main__":
    main()