"""
클래스별 폴더에서 랜덤 N장을 뽑아 640x640 letterbox 변환 결과를 비교 저장.
YOLO(Ultralytics)가 학습/추론 시 내부적으로 적용하는 것과 동일한 letterbox 로직 사용.

사용법:
    python check_letterbox_classes.py

D드라이브 경로가 스크립트 안에 하드코딩되어 있으니, 실행 전 TARGET_FOLDERS만 확인하세요.
결과는 각 클래스별로 output_dir 아래에
    원본_1.jpg, 원본_1_640.jpg, 원본_1_640_upscaled.jpg
형태로 3장씩 저장됩니다. (원본 / 실제학습입력 / 손실확인용 확대본)
"""

import cv2
import numpy as np
import os
import random
import glob

# ── 설정 ──────────────────────────────────────────────
TARGET_FOLDERS = {
    "0_manhole": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\0_manhole\renamed_copy\images",
    "1_pothole": r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\1_pothole\renamed_copy\images",
    "4_crack":   r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\4_crack\renamed_copy\images",
}
SAMPLE_N = 30
TARGET_SIZE = 640
OUTPUT_DIR = r"D:\Hanium_Bike_AI\retry_crack\letterbox_check"
RANDOM_SEED = 42
# ─────────────────────────────────────────────────────


def letterbox(img, new_size=640, color=(114, 114, 114)):
    """Ultralytics YOLO와 동일한 letterbox 리사이즈"""
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    dw = new_size - new_unpad[0]
    dh = new_size - new_unpad[1]
    dw /= 2
    dh /= 2

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    return padded, r, (left, top), (dw * 2, dh * 2)


def process_class(class_name, folder_path, sample_n, out_root):
    exts = ("*.jpg", "*.jpeg", "*.png")
    all_files = []
    for ext in exts:
        all_files.extend(glob.glob(os.path.join(folder_path, ext)))
        all_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))

    if not all_files:
        print(f"[{class_name}] 이미지가 없습니다: {folder_path}")
        return

    random.seed(RANDOM_SEED)
    sample = random.sample(all_files, min(sample_n, len(all_files)))

    out_dir = os.path.join(out_root, class_name)
    os.makedirs(out_dir, exist_ok=True)

    pad_ratios = []  # 유효 픽셀 비율 기록용

    for i, path in enumerate(sample, 1):
        img = cv2.imread(path)
        if img is None:
            print(f"  읽기 실패: {path}")
            continue

        h, w = img.shape[:2]
        resized640, ratio, pad, pad_total = letterbox(img, TARGET_SIZE)

        # 유효 이미지 영역 비율 계산 (패딩 제외 실제 이미지가 차지하는 비율)
        valid_w = TARGET_SIZE - pad_total[0]
        valid_h = TARGET_SIZE - pad_total[1]
        valid_ratio = (valid_w * valid_h) / (TARGET_SIZE * TARGET_SIZE)
        pad_ratios.append(valid_ratio)

        fname = f"{i:02d}_{os.path.splitext(os.path.basename(path))[0]}"
        cv2.imwrite(os.path.join(out_dir, f"{fname}_orig_{w}x{h}.jpg"), img)
        cv2.imwrite(os.path.join(out_dir, f"{fname}_640.jpg"), resized640)

        # 640본을 원본크기로 다시 키워서 디테일 손실 확인용
        upscaled = cv2.resize(resized640, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(out_dir, f"{fname}_640_upscaled.jpg"), upscaled)

    if pad_ratios:
        avg_valid = np.mean(pad_ratios) * 100
        min_valid = np.min(pad_ratios) * 100
        print(f"[{class_name}] {len(sample)}장 처리 완료")
        print(f"    평균 유효영역 비율: {avg_valid:.1f}%  (최소: {min_valid:.1f}%)")
        print(f"    → 유효비율이 낮을수록 패딩이 많아 실질 해상도가 줄어든 것")


def main():
    print(f"640x640 letterbox 변환 검증 시작 (클래스당 {SAMPLE_N}장)\n")
    for class_name, folder_path in TARGET_FOLDERS.items():
        process_class(class_name, folder_path, SAMPLE_N, OUTPUT_DIR)
        print()

    print(f"결과 저장 위치: {OUTPUT_DIR}")
    print("각 클래스 폴더에서 '_orig'와 '_640'을 나란히 열어서")
    print("특히 crack의 얇은 균열선이 640에서도 유지되는지 확인하세요.")


if __name__ == "__main__":
    main()
