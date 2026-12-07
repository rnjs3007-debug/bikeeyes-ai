from pathlib import Path
import shutil
import random
import json
import copy
from datetime import datetime

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import numpy as np


# =========================================================
# 1. 기본 설정
# =========================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

PRE_DIR = BASE_DIR / "01_preprocessed"
BAL_DIR = BASE_DIR / "02_balanced_20000"

TARGET_COUNT = 20000

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]

# 오늘 밤 자동 처리할 클래스 3개
CLASS_FOLDERS = [
    "04_water_container",
    "05_kickboard",
    "06_trash_pile",
]

# 증강 방식
# blur, noise 포함 버전
AUG_TYPES = [
    "bright",
    "dark",
    "contrast",
    "blur",
    "noise",
    "hflip",
]

random.seed(42)

# 로그 파일 저장 위치
LOG_DIR = BASE_DIR / "07_results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"balance_remaining_3classes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"


# =========================================================
# 2. 로그 출력 함수
# =========================================================

def log(message):
    """
    화면에도 출력하고, 로그 파일에도 저장한다.
    밤새 실행할 때 진행 상황 확인용.
    """
    text = str(message)
    print(text, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# =========================================================
# 3. JSON 읽기 / 저장 함수
# =========================================================

def load_json_safe(json_path):
    """
    JSON 파일을 여러 인코딩으로 안전하게 읽는다.
    공공데이터 JSON은 utf-8이 아니라 cp949/euc-kr인 경우가 있을 수 있음.
    """
    encodings = ["utf-8", "utf-8-sig", "cp949", "euc-kr"]

    last_error = None

    for enc in encodings:
        try:
            with open(json_path, "r", encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError as e:
            last_error = e
        except json.JSONDecodeError as e:
            last_error = e

    raise RuntimeError(f"JSON 파일을 읽을 수 없습니다: {json_path}\n마지막 오류: {last_error}")


def save_json_fast(data, save_path):
    """
    새로 생성하는 증강 JSON은 utf-8로 저장한다.
    indent를 제거해서 저장 속도와 파일 크기를 조금 줄인다.
    """
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


# =========================================================
# 4. 이미지 저장 함수
# =========================================================

def save_image(image, save_path):
    """
    PNG는 compress_level=1로 저장해서 속도를 조금 올린다.
    JPG는 quality=90으로 저장한다.
    """
    suffix = save_path.suffix.lower()

    if suffix == ".png":
        image.save(save_path, compress_level=1)
    elif suffix in [".jpg", ".jpeg"]:
        image.save(save_path, quality=90)
    else:
        image.save(save_path)


# =========================================================
# 5. 이미지 증강 함수
# =========================================================

def augment_image(image, aug_type):
    """
    이미지 증강 실행.

    반환값:
    - 증강된 이미지
    - 좌우반전 여부
    """

    if aug_type == "bright":
        return ImageEnhance.Brightness(image).enhance(1.25), False

    elif aug_type == "dark":
        return ImageEnhance.Brightness(image).enhance(0.75), False

    elif aug_type == "contrast":
        return ImageEnhance.Contrast(image).enhance(1.25), False

    elif aug_type == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1)), False

    elif aug_type == "noise":
        arr = np.array(image).astype(np.int16)
        noise = np.random.normal(0, 8, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr), False

    elif aug_type == "hflip":
        return ImageOps.mirror(image), True

    else:
        raise ValueError(f"알 수 없는 증강 방식: {aug_type}")


# =========================================================
# 6. 증강 JSON 수정 함수
# =========================================================

def update_json_for_aug(data, new_filename, aug_suffix, flip_horizontal=False):
    """
    증강 이미지에 맞춰 JSON 내용을 수정한다.

    bright / dark / contrast / blur / noise:
    - bbox 좌표 그대로 유지

    hflip:
    - bbox x 좌표만 수정
    """

    # 원본 JSON을 직접 건드리지 않도록 복사본 생성
    data = copy.deepcopy(data)

    image_width = data["images"]["width"]

    # 새 이미지 파일명으로 변경
    data["images"]["filename"] = new_filename

    # image id 수정
    if "id" in data["images"]:
        old_id = str(data["images"]["id"])
        new_id = f"{old_id}_{aug_suffix}"
        data["images"]["id"] = new_id
    else:
        new_id = aug_suffix

    # annotation 내부 수정
    for ann in data["annotation"]:

        if "image_id" in ann:
            ann["image_id"] = new_id

        if "meta_id" in ann:
            ann["meta_id"] = f"{ann['meta_id']}_{aug_suffix}"

        # 좌우 반전일 때 bbox x좌표 수정
        if flip_horizontal:
            x, y, w, h = ann["bbox"]
            new_x = image_width - x - w
            ann["bbox"] = [new_x, y, w, h]

    return data


# =========================================================
# 7. 파일 수집 함수
# =========================================================

def get_image_files(image_dir):
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.glob(f"*{ext}"))

    return image_files


def count_images(image_dir):
    count = 0

    for ext in IMAGE_EXTENSIONS:
        count += len(list(image_dir.glob(f"*{ext}")))

    return count


# =========================================================
# 8. 클래스 하나 처리 함수
# =========================================================

def balance_one_class(class_folder):
    log("=" * 80)
    log(f"클래스 처리 시작: {class_folder}")
    log("=" * 80)

    src_img_dir = PRE_DIR / class_folder / "images"
    src_json_dir = PRE_DIR / class_folder / "annotations_json"

    out_img_dir = BAL_DIR / class_folder / "images"
    out_json_dir = BAL_DIR / class_folder / "annotations_json"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_json_dir.mkdir(parents=True, exist_ok=True)

    # 원본 파일 목록
    image_files = get_image_files(src_img_dir)
    json_files = list(src_json_dir.glob("*.json"))

    image_dict = {p.stem: p for p in image_files}
    json_dict = {p.stem: p for p in json_files}

    matched_names = sorted(set(image_dict.keys()) & set(json_dict.keys()))

    log(f"01_preprocessed 원본 이미지 수: {len(image_files)}")
    log(f"01_preprocessed 원본 JSON 수: {len(json_files)}")
    log(f"원본 매칭 수: {len(matched_names)}")

    if len(matched_names) == 0:
        log("[중단] 매칭된 원본 데이터가 없습니다.")
        return

    # 현재 balanced 상태 확인
    current_image_count = count_images(out_img_dir)
    current_json_count = len(list(out_json_dir.glob("*.json")))

    log("")
    log(f"현재 balanced 이미지 수: {current_image_count}")
    log(f"현재 balanced JSON 수: {current_json_count}")

    # 이미 20,000장 완료된 경우
    if current_image_count >= TARGET_COUNT and current_json_count >= TARGET_COUNT:
        log(f"[건너뜀] {class_folder}는 이미 20,000장 이상입니다.")
        return

    # =====================================================
    # 8-1. 원본 전체 복사
    # =====================================================

    log("")
    log("원본 데이터 전체 복사 시작...")

    copied = 0
    skipped = 0

    for idx, name in enumerate(matched_names, start=1):
        src_img = image_dict[name]
        src_json = json_dict[name]

        dst_img = out_img_dir / src_img.name
        dst_json = out_json_dir / src_json.name

        if dst_img.exists() and dst_json.exists():
            skipped += 1
        else:
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_json, dst_json)
            copied += 1

        if idx % 3000 == 0:
            log(f"원본 복사 확인 진행: {idx} / {len(matched_names)}")

    log(f"새로 복사한 원본 수: {copied}")
    log(f"이미 있어서 건너뛴 원본 수: {skipped}")

    # =====================================================
    # 8-2. 부족 수량 계산
    # =====================================================

    balanced_image_count = count_images(out_img_dir)
    balanced_json_count = len(list(out_json_dir.glob("*.json")))

    need_count = TARGET_COUNT - balanced_image_count

    log("")
    log(f"원본 복사 후 balanced 이미지 수: {balanced_image_count}")
    log(f"원본 복사 후 balanced JSON 수: {balanced_json_count}")
    log(f"추가로 필요한 증강 수: {need_count}")

    if need_count <= 0:
        log("이미 20,000장 이상입니다. 추가 증강이 필요 없습니다.")
        return

    # 기존 증강 파일 수 확인
    existing_aug_count = len([
        p for p in get_image_files(out_img_dir)
        if "_aug" in p.stem
    ])

    start_aug_index = existing_aug_count + 1

    log(f"기존 증강 파일 수: {existing_aug_count}")
    log(f"새 증강 시작 번호: {start_aug_index}")

    # =====================================================
    # 8-3. 부족 수량 증강 생성
    # =====================================================

    log("")
    log("증강 생성 시작...")

    aug_created = 0
    attempts = 0
    max_attempts = need_count * 30

    while aug_created < need_count and attempts < max_attempts:
        attempts += 1

        # 원본 중 하나를 랜덤 선택
        name = random.choice(matched_names)

        img_path = image_dict[name]
        json_path = json_dict[name]

        # 증강 방식 순환 적용
        aug_global_index = start_aug_index + aug_created
        aug_type = AUG_TYPES[(aug_global_index - 1) % len(AUG_TYPES)]

        aug_suffix = f"aug{aug_global_index:05d}_{aug_type}"

        new_stem = f"{img_path.stem}_{aug_suffix}"
        new_img_name = f"{new_stem}{img_path.suffix}"
        new_json_name = f"{new_stem}.json"

        new_img_path = out_img_dir / new_img_name
        new_json_path = out_json_dir / new_json_name

        # 혹시 같은 이름이 있으면 건너뜀
        if new_img_path.exists() or new_json_path.exists():
            continue

        try:
            # 이미지 열기
            image = Image.open(img_path).convert("RGB")

            # 이미지 증강
            aug_image, flip_horizontal = augment_image(image, aug_type)

            # JSON 읽기: 인코딩 오류 방지
            data = load_json_safe(json_path)

            # JSON 수정
            data = update_json_for_aug(
                data=data,
                new_filename=new_img_name,
                aug_suffix=aug_suffix,
                flip_horizontal=flip_horizontal
            )

            # 저장
            save_image(aug_image, new_img_path)
            save_json_fast(data, new_json_path)

            aug_created += 1

            if aug_created % 500 == 0:
                log(f"{class_folder} 증강 진행: {aug_created} / {need_count}")

        except Exception as e:
            log("[오류 발생 - 해당 파일 건너뜀]")
            log(f"이미지: {img_path}")
            log(f"JSON: {json_path}")
            log(f"오류: {e}")
            continue

    if aug_created < need_count:
        log("[주의] 목표 증강 수량을 모두 채우지 못했습니다.")
        log(f"생성된 증강 수: {aug_created}")
        log(f"필요 증강 수: {need_count}")

    # =====================================================
    # 8-4. 최종 검증
    # =====================================================

    final_images = get_image_files(out_img_dir)
    final_jsons = list(out_json_dir.glob("*.json"))

    image_names = {p.stem for p in final_images}
    json_names = {p.stem for p in final_jsons}

    matched_final = image_names & json_names

    log("")
    log("=" * 80)
    log(f"{class_folder} 최종 결과")
    log(f"이미지 수: {len(final_images)}")
    log(f"JSON 수: {len(final_jsons)}")
    log(f"매칭 수: {len(matched_final)}")
    log(f"이미지만 있고 JSON 없는 수: {len(image_names - json_names)}")
    log(f"JSON만 있고 이미지 없는 수: {len(json_names - image_names)}")

    if (
        len(final_images) == TARGET_COUNT
        and len(final_jsons) == TARGET_COUNT
        and len(matched_final) == TARGET_COUNT
    ):
        log("검증 결과: 정상")
        log(f"{class_folder}는 20,000장 균형 데이터셋으로 정상 생성되었습니다.")
    else:
        log("검증 결과: 확인 필요")

    log("=" * 80)


# =========================================================
# 9. 전체 실행
# =========================================================

def main():
    log("남은 3개 클래스 균형 맞추기 시작")
    log(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"로그 파일: {LOG_FILE}")
    log("")

    for class_folder in CLASS_FOLDERS:
        balance_one_class(class_folder)

    log("")
    log("남은 3개 클래스 균형 맞추기 전체 완료")
    log(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()