from pathlib import Path
from PIL import Image, ImageOps
import shutil

# ============================================================
# Q75 손실 압축 일괄 적용 스크립트
# ------------------------------------------------------------
# 입력 폴더:
#   D:\Hanium_Bike_AI\retry_crack\output images
#
# 출력 폴더:
#   D:\Hanium_Bike_AI\retry_crack\output images_q75
#
# 기능:
#   - 입력 폴더 하위의 모든 폴더를 재귀적으로 탐색
#   - jpg, jpeg, png, bmp, webp 이미지를 JPEG Q75로 변환
#   - 원본 폴더 구조를 그대로 유지
#   - 원본 파일은 삭제/수정하지 않음
#   - PNG/BMP/WEBP도 .jpg로 변환 저장
#   - YOLO 라벨 txt는 건드리지 않음
# ============================================================

INPUT_ROOT = Path(r"D:\Hanium_Bike_AI\retry_crack\output images")
OUTPUT_ROOT = Path(r"D:\Hanium_Bike_AI\retry_crack\output images_q75")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
JPEG_QUALITY = 75


def make_unique_path(path: Path) -> Path:
    """출력 파일명이 이미 존재하면 _001, _002 형태로 중복 방지"""
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    index = 1
    while True:
        new_path = parent / f"{stem}_{index:03d}{suffix}"
        if not new_path.exists():
            return new_path
        index += 1


def convert_to_q75(src_path: Path, dst_path: Path) -> bool:
    """이미지 1장을 JPEG Q75로 변환"""
    try:
        with Image.open(src_path) as img:
            # EXIF 회전 정보 반영
            img = ImageOps.exif_transpose(img)

            # JPEG 저장을 위해 RGB 변환
            if img.mode in ("RGBA", "LA"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                alpha = img.getchannel("A")
                background.paste(img.convert("RGBA"), mask=alpha)
                img = background
            else:
                img = img.convert("RGB")

            dst_path.parent.mkdir(parents=True, exist_ok=True)

            img.save(
                dst_path,
                format="JPEG",
                quality=JPEG_QUALITY,
                optimize=True,
                progressive=True,
            )

        return True

    except Exception as e:
        print(f"[실패] {src_path}")
        print(f"       사유: {e}")
        return False


def main():
    if not INPUT_ROOT.exists():
        print("[오류] 입력 폴더가 존재하지 않습니다.")
        print(f"입력 폴더: {INPUT_ROOT}")
        return

    print("Q75 손실 압축 변환 시작")
    print(f"입력 폴더: {INPUT_ROOT}")
    print(f"출력 폴더: {OUTPUT_ROOT}")
    print("원본 파일은 수정하지 않습니다.")
    print("-" * 70)

    image_files = [
        p for p in INPUT_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not image_files:
        print("[안내] 변환할 이미지 파일이 없습니다.")
        return

    total = len(image_files)
    success = 0
    failed = 0

    for idx, src_path in enumerate(image_files, start=1):
        relative_path = src_path.relative_to(INPUT_ROOT)

        # 모든 결과는 jpg로 저장
        dst_relative_path = relative_path.with_suffix(".jpg")
        dst_path = OUTPUT_ROOT / dst_relative_path

        # 같은 stem의 jpg가 이미 생길 수 있는 경우 중복 방지
        dst_path = make_unique_path(dst_path)

        ok = convert_to_q75(src_path, dst_path)

        if ok:
            success += 1
            print(f"[{idx}/{total}] 완료: {relative_path} -> {dst_path.relative_to(OUTPUT_ROOT)}")
        else:
            failed += 1

    print("-" * 70)
    print("Q75 변환 완료")
    print(f"전체 이미지: {total}개")
    print(f"성공: {success}개")
    print(f"실패: {failed}개")
    print(f"결과 폴더: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
