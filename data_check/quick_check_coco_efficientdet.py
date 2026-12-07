import json
from pathlib import Path

DATASET_ROOT = Path(r"D:\Hanium_Bike_AI\05_datasets\EFFICIENTDET_D3_896")

ANNOT_DIR = DATASET_ROOT / "coco" / "annotations"
IMAGE_DIR = DATASET_ROOT / "images"

JSON_FILES = {
    "train": "instances_train.json",
    "val": "instances_val.json",
    "test": "instances_test.json",
}

for split, json_name in JSON_FILES.items():
    json_path = ANNOT_DIR / json_name
    image_split_dir = IMAGE_DIR / split

    print("\n" + "=" * 60)
    print(f"[CHECK] {split}")
    print(f"JSON: {json_path}")
    print(f"IMAGE DIR: {image_split_dir}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    category_ids = sorted({cat["id"] for cat in categories})
    ann_category_ids = sorted({ann["category_id"] for ann in annotations})

    print(f"images 개수: {len(images):,}")
    print(f"annotations 개수: {len(annotations):,}")
    print(f"categories id 목록: {category_ids}")
    print(f"annotation category_id 목록: {ann_category_ids}")

    if category_ids == [1, 2, 3, 4, 5, 6, 7]:
        print("[OK] categories id 정상")
    else:
        print("[ERROR] categories id 확인 필요")

    if 0 not in ann_category_ids and ann_category_ids == [1, 2, 3, 4, 5, 6, 7]:
        print("[OK] annotation category_id 정상")
    else:
        print("[ERROR] annotation category_id 확인 필요")

    # 이미지 파일 샘플 10개만 확인
    missing = []
    for img in images[:10]:
        file_name = img.get("file_name")
        img_path = image_split_dir / file_name
        if not img_path.exists():
            missing.append(file_name)

    if missing:
        print("[ERROR] 샘플 이미지 중 실제 파일이 없는 항목:")
        for m in missing:
            print(" -", m)
    else:
        print("[OK] 샘플 이미지 10개 실제 파일 존재 확인")

print("\n간단 검사 완료")