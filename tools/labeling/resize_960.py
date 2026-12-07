r"""
D:\gara 폴더 안의 4개 하위 폴더(0_manhole, 1_pothole, 3_bollard, 4_crack)에 있는
모든 이미지를 960x960으로 강제 리사이즈(비율 무시)합니다.

- LANCZOS 보간법을 사용해 확대/축소 시 계단 현상(jaggy) 없이 최대한 매끄럽게 처리합니다.
- 원본은 건드리지 않고, 각 폴더 옆에 "_960" 접미사가 붙은 새 폴더에 결과를 저장합니다.
  예) 0_manhole -> 0_manhole_960

사용법:
  1) 아래 BASE_DIR 값이 본인 경로와 맞는지 확인
  2) 터미널에서:  pip install pillow   (한 번만)
  3) python resize_960.py
"""

from pathlib import Path
from PIL import Image

# ===== 설정 =====
BASE_DIR = r"D:\gara"                       # gara 폴더 경로
FOLDERS = ["0_manhole", "1_pothole", "3_bollard", "4_crack"]
TARGET_SIZE = (960, 960)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OVERWRITE_ORIGINAL = False                  # True로 바꾸면 원본 폴더에 덮어씀 (주의!)
# ================


def resize_force(img: Image.Image, size) -> Image.Image:
    """비율 무시하고 강제로 target size에 맞춤. LANCZOS로 부드럽게 보간."""
    # 팔레트/투명 이미지 등 모드 문제 방지
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img.resize(size, Image.LANCZOS)


def process_folder(base: Path, folder_name: str):
    src_dir = base / folder_name
    if not src_dir.exists():
        print(f"[건너뜀] 폴더 없음: {src_dir}")
        return

    if OVERWRITE_ORIGINAL:
        dst_dir = src_dir
    else:
        dst_dir = base / f"{folder_name}_960"
        dst_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for f in sorted(src_dir.iterdir()):
        if f.suffix.lower() not in VALID_EXTS:
            continue
        try:
            with Image.open(f) as img:
                resized = resize_force(img, TARGET_SIZE)
                out_path = dst_dir / f.name
                # jpg는 품질 유지, png는 그대로 저장
                if f.suffix.lower() in (".jpg", ".jpeg"):
                    resized.save(out_path, quality=95)
                else:
                    resized.save(out_path)
            count += 1
        except Exception as e:
            print(f"  [오류] {f.name}: {e}")

    print(f"[완료] {folder_name}: {count}장 처리 -> {dst_dir}")


def main():
    base = Path(BASE_DIR)
    print(f"기준 경로: {base}")
    for folder in FOLDERS:
        process_folder(base, folder)
    print("\n모든 작업 완료.")


if __name__ == "__main__":
    main()
