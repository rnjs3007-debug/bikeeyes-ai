from pathlib import Path
import shutil
import random
from datetime import datetime

# =========================================================
# 1. 기본 경로 설정
# =========================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

BAL_DIR = BASE_DIR / "02_balanced_20000"
SPLIT_DIR = BASE_DIR / "04_split"

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

CLASS_FOLDERS = [
    "00_manhole",
    "01_pothole",
    "02_flood_area",
    "03_box",
    "04_water_container",
    "05_kickboard",
    "06_trash_pile",
]

# 클래스당 분리 수량
TRAIN_COUNT = 14000
VAL_COUNT = 4000
TEST_COUNT = 2000
TOTAL_COUNT = TRAIN_COUNT + VAL_COUNT + TEST_COUNT

# 랜덤 고정
# 같은 seed를 사용하면 매번 같은 방식으로 분리됩니다.
random.seed(42)

# 로그 저장 위치
LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"make_04_split_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"


# =========================================================
# 2. 로그 함수
# =========================================================

def log(message):
    text = str(message)
    print(text, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# =========================================================
# 3. 이미지 파일 수집 함수
# =========================================================

def get_image_files(image_dir):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return image_files


# =========================================================
# 4. split 폴더 생성 함수
# =========================================================

def create_split_folders():
    for split_name in ["train", "val", "test"]:
        for class_folder in CLASS_FOLDERS:
            (SPLIT_DIR / split_name / class_folder / "images").mkdir(parents=True, exist_ok=True)
            (SPLIT_DIR / split_name / class_folder / "annotations_json").mkdir(parents=True, exist_ok=True)


# =========================================================
# 5. 클래스 하나 분리 함수
# =========================================================

def split_one_class(class_folder):
    log("=" * 80)
    log(f"분리 시작: {class_folder}")
    log("=" * 80)

    src_img_dir = BAL_DIR / class_folder / "images"
    src_json_dir = BAL_DIR / class_folder / "annotations_json"

    image_files = get_image_files(src_img_dir)
    json_files = list(src_json_dir.glob("*.json"))

    image_dict = {p.stem: p for p in image_files}
    json_dict = {p.stem: p for p in json_files}

    image_names = set(image_dict.keys())
    json_names = set(json_dict.keys())

    matched_names = sorted(image_names & json_names)

    image_without_json = image_names - json_names
    json_without_image = json_names - image_names

    log(f"이미지 수: {len(image_files)}")
    log(f"JSON 수: {len(json_files)}")
    log(f"매칭 수: {len(matched_names)}")
    log(f"이미지만 있고 JSON 없는 수: {len(image_without_json)}")
    log(f"JSON만 있고 이미지 없는 수: {len(json_without_image)}")

    if len(matched_names) < TOTAL_COUNT:
        raise ValueError(
            f"{class_folder} 매칭 수가 {TOTAL_COUNT}보다 적습니다. "
            f"현재 매칭 수: {len(matched_names)}"
        )

    # 혹시 20,000장보다 많으면 20,000장만 사용
    selected_names = random.sample(matched_names, TOTAL_COUNT)

    train_names = selected_names[:TRAIN_COUNT]
    val_names = selected_names[TRAIN_COUNT:TRAIN_COUNT + VAL_COUNT]
    test_names = selected_names[TRAIN_COUNT + VAL_COUNT:]

    split_info = {
        "train": train_names,
        "val": val_names,
        "test": test_names,
    }

    for split_name, names in split_info.items():
        out_img_dir = SPLIT_DIR / split_name / class_folder / "images"
        out_json_dir = SPLIT_DIR / split_name / class_folder / "annotations_json"

        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_json_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        skipped = 0

        for idx, name in enumerate(names, start=1):
            src_img = image_dict[name]
            src_json = json_dict[name]

            dst_img = out_img_dir / src_img.name
            dst_json = out_json_dir / src_json.name

            # 이미 존재하면 건너뜀
            if dst_img.exists() and dst_json.exists():
                skipped += 1
            else:
                shutil.copy2(src_img, dst_img)
                shutil.copy2(src_json, dst_json)
                copied += 1

            if idx % 3000 == 0:
                log(f"{split_name} 복사 진행: {idx} / {len(names)}")

        log(f"{split_name} 새로 복사한 수: {copied}")
        log(f"{split_name} 이미 있어서 건너뛴 수: {skipped}")

    log("")
    log(f"{class_folder} 분리 완료")
    log(f"train: {len(train_names)}")
    log(f"val: {len(val_names)}")
    log(f"test: {len(test_names)}")
    log("=" * 80)


# =========================================================
# 6. 04_split 검증 함수
# =========================================================

def verify_split():
    log("")
    log("=" * 80)
    log("04_split 전체 검증 시작")
    log("=" * 80)

    expected_counts = {
        "train": TRAIN_COUNT,
        "val": VAL_COUNT,
        "test": TEST_COUNT,
    }

    all_ok = True

    for split_name in ["train", "val", "test"]:
        log("")
        log(f"[{split_name}]")

        for class_folder in CLASS_FOLDERS:
            image_dir = SPLIT_DIR / split_name / class_folder / "images"
            json_dir = SPLIT_DIR / split_name / class_folder / "annotations_json"

            image_files = get_image_files(image_dir)
            json_files = list(json_dir.glob("*.json"))

            image_names = {p.stem for p in image_files}
            json_names = {p.stem for p in json_files}

            matched = image_names & json_names

            expected = expected_counts[split_name]

            ok = (
                len(image_files) == expected
                and len(json_files) == expected
                and len(matched) == expected
            )

            if not ok:
                all_ok = False

            log(
                f"{class_folder} | "
                f"이미지: {len(image_files)} | "
                f"JSON: {len(json_files)} | "
                f"매칭: {len(matched)} | "
                f"기대값: {expected} | "
                f"{'정상' if ok else '확인 필요'}"
            )

    log("")
    if all_ok:
        log("04_split 전체 검증 결과: 정상")
    else:
        log("04_split 전체 검증 결과: 확인 필요")

    log("=" * 80)


# =========================================================
# 7. 전체 실행
# =========================================================

def main():
    log("04_split 생성 시작")
    log(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"로그 파일: {LOG_FILE}")
    log("")

    create_split_folders()

    for class_folder in CLASS_FOLDERS:
        split_one_class(class_folder)

    verify_split()

    log("")
    log("04_split 생성 전체 완료")
    log(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()