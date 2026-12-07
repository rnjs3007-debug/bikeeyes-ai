import shutil
from pathlib import Path


# ============================================================
# crack 루트 이미지 중복 확인 후 image 폴더로 이동
# ------------------------------------------------------------
# 기준 폴더:
#   D:\Hanium_Bike_AI\retry_crack\output images_q75(kookjeong_select)\crack
#
# 확인할 폴더:
#   crack\txt\images
#   crack\txt2\images
#
# 동작:
#   1) txt\images, txt2\images 안의 이미지 파일명을 수집
#   2) crack 폴더 바로 아래에 있는 이미지 중
#      위 파일명과 같은 이미지가 있으면
#   3) crack\image 폴더로 이동
#
# 주의:
#   처음에는 DRY_RUN = True 상태입니다.
#   실제 이동하려면 DRY_RUN = False 로 바꾼 뒤 실행하세요.
# ============================================================


BASE_DIR = Path(r"D:\Hanium_Bike_AI\retry_crack\output images_q75(kookjeong_select)\crack")

# 중복 여부를 확인할 기준 폴더들
REFERENCE_IMAGE_DIRS = [
    BASE_DIR / "txt" / "images",
    BASE_DIR / "txt2" / "images",
]

# crack 폴더 바로 아래에 있는 중복 이미지를 이동할 폴더
MOVE_TO_DIR = BASE_DIR / "image"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

# True  = 실제 이동하지 않고 이동 예정 목록만 출력
# False = 실제 이동
DRY_RUN = True


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def collect_reference_filenames(reference_dirs):
    """
    txt/images, txt2/images 안에 있는 이미지 파일명을 수집합니다.
    대소문자 차이를 막기 위해 lower() 기준으로 비교합니다.
    """
    names = set()

    for folder in reference_dirs:
        if not folder.exists():
            print(f"[경고] 기준 폴더 없음: {folder}")
            continue

        count = 0

        for path in folder.iterdir():
            if is_image_file(path):
                names.add(path.name.lower())
                count += 1

        print(f"[기준 수집] {folder} → {count}개")

    return names


def collect_base_images(base_dir: Path):
    """
    crack 폴더 바로 아래에 있는 이미지 파일만 수집합니다.
    하위 폴더 안의 이미지는 대상에서 제외합니다.
    """
    images = []

    for path in base_dir.iterdir():
        if is_image_file(path):
            images.append(path)

    return images


def unique_destination_path(dst_dir: Path, filename: str) -> Path:
    """
    이동 위치에 같은 파일명이 이미 있으면 덮어쓰지 않고
    _dup1, _dup2 형태로 저장합니다.
    """
    dst_path = dst_dir / filename

    if not dst_path.exists():
        return dst_path

    stem = Path(filename).stem
    suffix = Path(filename).suffix

    idx = 1
    while True:
        candidate = dst_dir / f"{stem}_dup{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def main():
    print("=" * 80)
    print("crack 루트 이미지 중복 확인 후 image 폴더로 이동")
    print("=" * 80)
    print(f"작업 기준 폴더: {BASE_DIR}")
    print(f"이동 대상 폴더: {MOVE_TO_DIR}")
    print(f"DRY_RUN       : {DRY_RUN}")
    print("-" * 80)

    if not BASE_DIR.exists():
        print(f"[오류] 기준 폴더가 없습니다: {BASE_DIR}")
        return

    reference_names = collect_reference_filenames(REFERENCE_IMAGE_DIRS)

    if not reference_names:
        print("[중단] txt/images 또는 txt2/images에서 기준 이미지 파일명을 찾지 못했습니다.")
        return

    base_images = collect_base_images(BASE_DIR)

    move_targets = [
        path for path in base_images
        if path.name.lower() in reference_names
    ]

    print("-" * 80)
    print(f"기준 파일명 수                  : {len(reference_names)}")
    print(f"crack 폴더 바로 아래 이미지 수  : {len(base_images)}")
    print(f"이동 대상 중복 이미지 수        : {len(move_targets)}")
    print("-" * 80)

    if not move_targets:
        print("이동할 중복 이미지가 없습니다.")
        return

    if not DRY_RUN:
        MOVE_TO_DIR.mkdir(parents=True, exist_ok=True)

    moved_count = 0

    for src_path in move_targets:
        dst_path = unique_destination_path(MOVE_TO_DIR, src_path.name)

        if DRY_RUN:
            print(f"[이동 예정] {src_path.name}")
            print(f"          {src_path}")
            print(f"       -> {dst_path}")
        else:
            shutil.move(str(src_path), str(dst_path))
            moved_count += 1
            print(f"[이동 완료] {src_path.name}")

    print("-" * 80)

    if DRY_RUN:
        print("현재는 DRY_RUN=True 상태라 실제 이동하지 않았습니다.")
        print("목록이 맞으면 코드에서 DRY_RUN = False 로 바꾼 뒤 다시 실행하세요.")
    else:
        print(f"실제 이동 완료: {moved_count}개")
        print(f"이동된 위치   : {MOVE_TO_DIR}")

    print("=" * 80)


if __name__ == "__main__":
    main()
