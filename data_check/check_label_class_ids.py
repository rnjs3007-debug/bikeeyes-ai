from pathlib import Path
from collections import Counter

ROOT = Path(r"D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final")
SPLITS = ["train", "val", "test"]

VALID_IDS = {0, 1, 2, 3, 4}

for split in SPLITS:
    labels_dir = ROOT / "labels" / split
    label_files = sorted(labels_dir.glob("*.txt"))

    counter = Counter()
    invalid_files = []

    for label_path in label_files:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) < 5:
                    invalid_files.append((label_path.name, "형식 오류", line))
                    continue

                try:
                    class_id = int(float(parts[0]))
                except ValueError:
                    invalid_files.append((label_path.name, "class_id 변환 오류", line))
                    continue

                counter[class_id] += 1

                if class_id not in VALID_IDS:
                    invalid_files.append((label_path.name, "범위 밖 class_id", line))

    print("\n==============================")
    print(f"[{split}]")
    print("==============================")
    print("class id별 객체 수:")
    for cid in sorted(counter.keys()):
        print(f"  {cid}: {counter[cid]}")

    print(f"문제 라벨 수: {len(invalid_files)}")

    if invalid_files:
        print("문제 예시:")
        for item in invalid_files[:10]:
            print(" ", item)