import os
import cv2
import csv
import torch
import numpy as np
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# =============================================
# 경로 설정
# =============================================
MODEL_PATH = "/mnt/d/Hanium_Bike_AI/06_models/deeplabv3plus/best_model.pt"
OUTPUT_DIR = "/mnt/d/Hanium_Bike_AI/06_models/deeplabv3plus/video_inference"
os.makedirs(OUTPUT_DIR, exist_ok=True)

VIDEO_LIST = [
    "/mnt/d/Hanium_Bike_AI/test_video/Jinju/20260605_073020.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Jinju/20260605_164531.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Jinju/20260605_172738_1.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Sacheon/20260606_171830.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Sacheon/20260606_182206.mp4",
]

IMAGE_SIZE   = 512                 # 학습 때 사용한 입력 크기와 동일하게
MASK_THRESH  = 0.5                 # crack 확률 임계값
OVERLAY_COLOR = (0, 0, 255)        # crack 표시 색 (B,G,R) - 빨강
OVERLAY_ALPHA = 0.5                # 오버레이 투명도

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 디바이스: {DEVICE}")


# =============================================
# 모델 로드
# =============================================
print("모델 로드 중...")
model = smp.DeepLabV3Plus(
    encoder_name    = "resnet101",
    encoder_weights = None,   # 추론이므로 imagenet weight 새로 받을 필요 없음
    in_channels     = 3,
    classes         = 2,      # 배경 / crack (학습 때와 동일하게)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("모델 로드 완료!\n")


# =============================================
# 전처리 (학습 때와 동일한 정규화)
# =============================================
transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


# =============================================
# padding 정보 포함 resize (학습 전처리와 동일 로직)
# =============================================
def resize_with_padding(image, target_size=(512, 512)):
    h, w = image.shape[:2]
    th, tw = target_size
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_top    = (th - new_h) // 2
    pad_bottom = th - new_h - pad_top
    pad_left   = (tw - new_w) // 2
    pad_right  = tw - new_w - pad_left

    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom,
                                 pad_left, pad_right,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, (pad_top, pad_bottom, pad_left, pad_right, scale)


def remove_padding_and_resize_back(mask_512, pad_info, original_size):
    pad_top, pad_bottom, pad_left, pad_right, scale = pad_info
    oh, ow = original_size

    h512, w512 = mask_512.shape[:2]
    # 패딩 제거
    mask_cropped = mask_512[pad_top:h512 - pad_bottom, pad_left:w512 - pad_right]
    # 원본 크기로 복원
    mask_original = cv2.resize(mask_cropped, (ow, oh), interpolation=cv2.INTER_NEAREST)
    return mask_original


# =============================================
# 단일 프레임 추론
# =============================================
def infer_frame(frame, model):
    original_h, original_w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    padded, pad_info = resize_with_padding(rgb, (IMAGE_SIZE, IMAGE_SIZE))

    augmented = transform(image=padded)
    input_tensor = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1)[0, 1]   # class 1 = crack 확률
        mask_512 = (prob > MASK_THRESH).cpu().numpy().astype(np.uint8)

    mask_original = remove_padding_and_resize_back(
        mask_512, pad_info, (original_h, original_w))

    crack_pixel_count = int(mask_original.sum())
    crack_ratio = crack_pixel_count / (original_h * original_w)

    return mask_original, crack_pixel_count, crack_ratio


# =============================================
# 프레임에 마스크 오버레이
# =============================================
def overlay_mask(frame, mask):
    overlay = frame.copy()
    overlay[mask == 1] = OVERLAY_COLOR
    blended = cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0)

    # crack 외곽선도 같이 그려서 더 잘 보이게
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (0, 255, 255), 1)

    return blended


# =============================================
# 동영상 단위 처리
# =============================================
def process_video(video_path, model, csv_writer):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n{'='*50}")
    print(f"처리 중: {video_name}")
    print(f"{'='*50}")

    cap = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video_path = os.path.join(OUTPUT_DIR, f"{video_name}_crack_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_idx = 0
    crack_detected_frames = 0

    pbar = tqdm(total=total_frames, desc=video_name)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        mask, pixel_count, ratio = infer_frame(frame, model)

        if pixel_count > 0:
            crack_detected_frames += 1

        csv_writer.writerow([
            video_name, frame_idx, round(frame_idx / fps, 2),
            pixel_count, round(ratio * 100, 4)
        ])

        frame_drawn = overlay_mask(frame, mask)

        # 화면에 텍스트 정보 표시
        text = f"crack pixels: {pixel_count} ({ratio*100:.2f}%)"
        cv2.putText(frame_drawn, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        out.write(frame_drawn)

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    print(f"  결과 동영상 저장: {output_video_path}")
    print(f"  crack 탐지된 프레임: {crack_detected_frames} / {frame_idx} "
          f"({crack_detected_frames/frame_idx*100:.1f}%)")

    return crack_detected_frames, frame_idx


# =============================================
# 메인 실행
# =============================================
csv_path = os.path.join(OUTPUT_DIR, "crack_detection_results.csv")

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["video_name", "frame_idx", "time_sec",
                      "crack_pixel_count", "crack_area_ratio(%)"])

    summary = {}
    for video_path in VIDEO_LIST:
        if not os.path.exists(video_path):
            print(f"[건너뜀] 파일 없음: {video_path}")
            continue
        detected, total = process_video(video_path, model, writer)
        summary[os.path.basename(video_path)] = (detected, total)

print("\n" + "=" * 50)
print("  전체 동영상 crack 추론 완료!")
print(f"  결과 동영상 폴더: {OUTPUT_DIR}")
print(f"  결과 CSV: {csv_path}")
print("=" * 50)

print("\n[전체 요약]")
for video_name, (detected, total) in summary.items():
    print(f"  {video_name}: {detected}/{total} 프레임에서 crack 탐지 "
          f"({detected/total*100:.1f}%)")
