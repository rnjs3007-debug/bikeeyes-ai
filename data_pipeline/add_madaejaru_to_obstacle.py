from pathlib import Path
import shutil

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

SOURCE_FOLDER = (
    BASE_DIR
    / "00_raw_data"
    / "motorcycle_safety_facility"
    / "source_extracted_original"
    / "TS_Bounding Box_24.방치물(마대자루)"
)

LABEL_FOLDER = (
    BASE_DIR
    / "00_raw_data"
    / "motorcycle_safety_facility"
    / "labeling_extracted_original"
    / "TL_Bounding Box_24.방치물(마대자루)"
)

OUT_IMAGE_DIR = BASE_DIR / "01_preprocessed" / "obstacle" / "images"
OUT_JSON_DIR = BASE_DIR / "01_preprocessed" / "obstacle" / "annotations_json"

OUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)

image_files = []
for ext in ["*.png", "*.jpg", "*.jpeg"]:
    image_files.extend(SOURCE_FOLDER.rglob(ext))

json_files = list(LABEL_FOLDER.rglob("*.json"))

image_dict = {p.stem: p for p in image_files}
json_dict = {p.stem: p for p in json_files}

matched_names = sorted(set(image_dict.keys()) & set(json_dict.keys()))

print("=" * 60)
print("24.방치물(마대자루)")
print("=" * 60)
print("이미지 폴더:", SOURCE_FOLDER)
print("JSON 폴더:", LABEL_FOLDER)
print("이미지 수:", len(image_files))
print("JSON 수:", len(json_files))
print("매칭 수:", len(matched_names))
print("이미지 없는 JSON 수:", len(set(json_dict.keys()) - set(image_dict.keys())))
print("JSON 없는 이미지 수:", len(set(image_dict.keys()) - set(json_dict.keys())))

copied = 0

for idx, name in enumerate(matched_names, start=1):
    shutil.copy2(image_dict[name], OUT_IMAGE_DIR / image_dict[name].name)
    shutil.copy2(json_dict[name], OUT_JSON_DIR / json_dict[name].name)

    copied += 1

    if idx % 3000 == 0:
        print(f"진행률: {idx}/{len(matched_names)}")

print()
print("복사 완료:", copied)
print("=" * 60)