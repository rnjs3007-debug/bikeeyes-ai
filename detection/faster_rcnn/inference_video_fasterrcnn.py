import os
import cv2
import csv
import torch
import torchvision
import numpy as np
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

# =============================================
# 경로 설정
# =============================================
MODEL_PATH = "/mnt/d/Hanium_Bike_AI/07_results/FasterRCNN_640_5class_results/best_model.pth"
OUTPUT_DIR = "/mnt/d/Hanium_Bike_AI/07_results/FasterRCNN_640_5class_results/video_inference"
os.makedirs(OUTPUT_DIR, exist_ok=True)

VIDEO_LIST = [
    "/mnt/d/Hanium_Bike_AI/test_video/Jinju/20260605_073020.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Jinju/20260605_164531.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Jinju/20260605_172738_1.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Sacheon/20260606_171830.mp4",
    "/mnt/d/Hanium_Bike_AI/test_video/Sacheon/20260606_182206.mp4",
]

# =============================================
# 클래스 정의 (0번은 background)
# =============================================
CLASS_NAMES = {
    0: "background",
    1: "manhole",
    2: "pothole",
    3: "flood_area",
    4: "bollard",
    5: "crack",
}
NUM_CLASSES = len(CLASS_NAMES)  # 6 (background 포함)

# 클래스별 박스 색상 (B, G, R)
CLASS_COLORS = {
    1: (255, 200, 0),    # manhole - 하늘색 계열
    2: (0, 140, 255),    # pothole - 주황
    3: (255, 0, 0),      # flood_area - 파랑
    4: (0, 255, 255),    # bollard - 노랑
    5: (0, 0, 255),      # crack - 빨강
}

CONF_THRESHOLD = 0.5  # 신뢰도 임계값

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 디바이스: {DEVICE}")


# =============================================
# 모델 로드
# =============================================
def load_model(model_path, num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    checkpoint = torch.load(model_path, map_location=DEVICE)

    # checkpoint 형태에 따라 처리 (state_dict 단독 저장 / dict로 감싼 저장 둘 다 대응)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


print("모델 로드 중...")
model = load_model(MODEL_PATH, NUM_CLASSES)
print("모델 로드 완료!\n")


# =============================================
# 단일 프레임 추론
# =============================================
def infer_frame(frame, model):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img / 255.0).permute(2, 0, 1).float().to(DEVICE)

    with torch.no_grad():
        outputs = model([img_tensor])[0]

    boxes  = outputs["boxes"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()

    # 임계값 필터링
    keep = scores >= CONF_THRESHOLD
    return boxes[keep], labels[keep], scores[keep]


# =============================================
# 프레임에 박스 그리기
# =============================================
def draw_boxes(frame, boxes, labels, scores):
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.astype(int)
        color = CLASS_COLORS.get(int(label), (200, 200, 200))
        class_name = CLASS_NAMES.get(int(label), "unknown")

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{class_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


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

    output_video_path = os.path.join(OUTPUT_DIR, f"{video_name}_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_idx = 0
    detection_count = {name: 0 for name in CLASS_NAMES.values() if name != "background"}

    pbar = tqdm(total=total_frames, desc=video_name)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        boxes, labels, scores = infer_frame(frame, model)

        # csv 기록 (탐지된 객체만)
        for box, label, score in zip(boxes, labels, scores):
            class_name = CLASS_NAMES.get(int(label), "unknown")
            detection_count[class_name] = detection_count.get(class_name, 0) + 1
            x1, y1, x2, y2 = box
            csv_writer.writerow([
                video_name, frame_idx, round(frame_idx / fps, 2),
                class_name, round(float(score), 4),
                round(float(x1), 1), round(float(y1), 1),
                round(float(x2), 1), round(float(y2), 1),
            ])

        frame_drawn = draw_boxes(frame, boxes, labels, scores)
        out.write(frame_drawn)

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    print(f"  결과 동영상 저장: {output_video_path}")
    print(f"  클래스별 탐지 횟수(전체 프레임 누적):")
    for name, cnt in detection_count.items():
        print(f"    - {name}: {cnt}")

    return detection_count


# =============================================
# 메인 실행
# =============================================
csv_path = os.path.join(OUTPUT_DIR, "detection_results.csv")

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["video_name", "frame_idx", "time_sec",
                      "class_name", "confidence",
                      "x1", "y1", "x2", "y2"])

    summary = {}
    for video_path in VIDEO_LIST:
        if not os.path.exists(video_path):
            print(f"[건너뜀] 파일 없음: {video_path}")
            continue
        counts = process_video(video_path, model, writer)
        summary[os.path.basename(video_path)] = counts

print("\n" + "=" * 50)
print("  전체 동영상 추론 완료!")
print(f"  결과 동영상 폴더: {OUTPUT_DIR}")
print(f"  결과 CSV: {csv_path}")
print("=" * 50)

print("\n[전체 요약]")
for video_name, counts in summary.items():
    print(f"\n{video_name}")
    for cls, cnt in counts.items():
        print(f"  {cls}: {cnt}")
