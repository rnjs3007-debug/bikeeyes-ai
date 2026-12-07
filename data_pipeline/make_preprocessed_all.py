from pathlib import Path
import shutil

# =========================
# 1. 기본 경로 설정
# =========================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

RAW_DIR = BASE_DIR / "00_raw_data" / "motorcycle_safety_facility"

SOURCE_DIR = RAW_DIR / "source_extracted_original"
LABEL_DIR = RAW_DIR / "labeling_extracted_original"

PRE_DIR = BASE_DIR / "01_preprocessed"

# =========================
# 2. 클래스 매핑 설정
# =========================
# key   : 원본 폴더명에 포함된 클래스명
# value : 우리 프로젝트에서 사용할 클래스명

CLASS_MAPPING = {
    "12.맨홀": "manhole",
    "26.포트홀": "pothole",
    "27.침수구간": "flood_area",

    "20.방치물(폐타이어)": "obstacle",
    "21.방치물(박스)": "obstacle",
    "22.방치물(물통 등)": "obstacle",
    "23.방치물(전동킥보드)": "obstacle",
    "24.방치물(마대자루)": "obstacle",
}

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]


# =========================
# 3. 폴더 찾기 함수
# =========================

def find_folder(base_dir: Path, keyword: str):
    """
    base_dir 아래에서 keyword가 포함된 폴더를 찾는다.
    예: keyword = '26.포트홀'
    """
    folders = [p for p in base_dir.rglob("*") if p.is_dir() and keyword in p.name]

    if not folders:
        return None

    return folders[0]


# =========================
# 4. 이미지 파일 수집 함수
# =========================

def collect_images(folder: Path):
    """
    폴더 안의 이미지 파일을 모두 수집한다.
    """
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(folder.rglob(f"*{ext}"))

    return image_files


# =========================
# 5. 전처리 실행
# =========================

total_matched = 0
total_json_without_image = 0
total_image_without_json = 0

print("전처리 시작")
print("=" * 70)

for original_class, target_class in CLASS_MAPPING.items():
    print(f"\n원본 클래스: {original_class}")
    print(f"프로젝트 클래스: {target_class}")

    source_folder = find_folder(SOURCE_DIR, original_class)
    label_folder = find_folder(LABEL_DIR, original_class)

    if source_folder is None:
        print("이미지 폴더를 찾지 못했습니다. 건너뜁니다.")
        continue

    if label_folder is None:
        print("JSON 폴더를 찾지 못했습니다. 건너뜁니다.")
        continue

    out_image_dir = PRE_DIR / target_class / "images"
    out_json_dir = PRE_DIR / target_class / "annotations_json"

    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_json_dir.mkdir(parents=True, exist_ok=True)

    image_files = collect_images(source_folder)
    json_files = list(label_folder.rglob("*.json"))

    image_dict = {p.stem: p for p in image_files}
    json_dict = {p.stem: p for p in json_files}

    matched_names = sorted(set(image_dict.keys()) & set(json_dict.keys()))

    json_without_image = sorted(set(json_dict.keys()) - set(image_dict.keys()))
    image_without_json = sorted(set(image_dict.keys()) - set(json_dict.keys()))

    print("이미지 폴더:", source_folder)
    print("라벨 폴더:", label_folder)
    print("이미지 수:", len(image_files))
    print("JSON 수:", len(json_files))
    print("매칭된 수:", len(matched_names))
    print("이미지 없는 JSON 수:", len(json_without_image))
    print("JSON 없는 이미지 수:", len(image_without_json))

    # 매칭된 파일만 복사
    copied_count = 0

    for name in matched_names:
        src_img = image_dict[name]
        src_json = json_dict[name]

        dst_img = out_image_dir / src_img.name
        dst_json = out_json_dir / src_json.name

        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_json, dst_json)

        copied_count += 1

    print("복사 완료 수:", copied_count)

    total_matched += len(matched_names)
    total_json_without_image += len(json_without_image)
    total_image_without_json += len(image_without_json)

print("\n" + "=" * 70)
print("전체 전처리 완료")
print("전체 매칭 파일 수:", total_matched)
print("전체 이미지 없는 JSON 수:", total_json_without_image)
print("전체 JSON 없는 이미지 수:", total_image_without_json)
print("=" * 70)