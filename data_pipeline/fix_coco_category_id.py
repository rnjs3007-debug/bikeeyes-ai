import json
from pathlib import Path

# COCO annotation json 폴더 경로
ANNOT_DIR = Path(r"D:\Hanium_Bike_AI\05_datasets\EFFICIENTDET_D3_896\coco\annotations")

# 현재 실제 파일명
JSON_FILES = [
    "instances_train.json",
    "instances_val.json",
    "instances_test.json",
]

for file_name in JSON_FILES:
    json_path = ANNOT_DIR / file_name

    if not json_path.exists():
        print(f"[SKIP] 파일 없음: {json_path}")
        continue

    print(f"\n[LOAD] {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 원본 백업
    backup_path = json_path.with_name(json_path.stem + "_backup_before_id_fix.json")
    if not backup_path.exists():
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[BACKUP] 원본 백업 생성: {backup_path}")
    else:
        print(f"[BACKUP] 기존 백업 존재: {backup_path}")

    # 수정 전 확인
    before_category_ids = sorted({cat["id"] for cat in data.get("categories", [])})
    before_annotation_ids = sorted({ann["category_id"] for ann in data.get("annotations", [])})

    print(f"[BEFORE] categories id: {before_category_ids}")
    print(f"[BEFORE] annotation category_id: {before_annotation_ids}")

    # categories id: 0~6 -> 1~7
    for category in data.get("categories", []):
        category["id"] = int(category["id"]) + 1

    # annotations category_id: 0~6 -> 1~7
    for annotation in data.get("annotations", []):
        annotation["category_id"] = int(annotation["category_id"]) + 1

    # 수정 후 확인
    after_category_ids = sorted({cat["id"] for cat in data.get("categories", [])})
    after_annotation_ids = sorted({ann["category_id"] for ann in data.get("annotations", [])})

    print(f"[AFTER] categories id: {after_category_ids}")
    print(f"[AFTER] annotation category_id: {after_annotation_ids}")

    # 수정본 저장
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[OK] 수정 완료: {json_path}")

print("\n전체 작업 완료")