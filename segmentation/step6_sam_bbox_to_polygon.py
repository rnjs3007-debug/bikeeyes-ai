"""
6단계: 로컬 SAM을 이용해 crack bbox 라벨을 폴리곤(YOLO segmentation 형식)으로
일괄 변환한다. Roboflow를 거치지 않고 완전히 로컬에서 처리한다.

대상 폴더: source_A_only4_base, source_B_testbed_real (각각 train/val/test 등)
각 라벨(.txt)의 bbox(class x_center y_center w h, 0~1 정규화)를 읽어서
SAM에 bbox 프롬프트로 넣고, 결과 마스크의 윤곽선을 폴리곤 좌표로 변환해
같은 class id로 새 라벨(.txt)에 저장한다.

실행 전 준비:
    pip install ultralytics opencv-python --break-system-packages   (Windows는 --break-system-packages 불필요)
    SAM 모델 가중치는 첫 실행 시 ultralytics가 자동 다운로드한다 (sam2_b.pt 기준 약 150MB)

주의:
- GPU(cuda)가 있으면 자동으로 사용한다. RTX 3060 기준 3,150장 처리에 상당한 시간이 걸릴 수 있다.
- 원본 bbox 라벨 파일은 건드리지 않고, 별도 labels_polygon 폴더에 새로 저장한다.
"""

import os
import glob
import cv2
import numpy as np
from ultralytics import SAM

# ---------- 설정 ----------
TARGET_DIRS = [
    r"D:\Hanium_Bike_AI\segmentation_crack\source_A_only4_base",
    r"D:\Hanium_Bike_AI\segmentation_crack\source_B_testbed_real",
]
SPLITS_PER_DIR = {
    r"D:\Hanium_Bike_AI\segmentation_crack\source_A_only4_base": ["train", "val", "test"],
    r"D:\Hanium_Bike_AI\segmentation_crack\source_B_testbed_real": ["train", "val", "test_holdout"],
}

SAM_MODEL_NAME = "sam2_b.pt"   # ultralytics가 처음 실행 시 자동 다운로드
MIN_POLYGON_POINTS = 3         # 폴리곤이 되려면 최소 3개 점 필요
POLYGON_SIMPLIFY_EPSILON_RATIO = 0.005  # 폴리곤 점 개수를 줄여 라벨 파일을 가볍게 함

# ---------- SAM 모델 로드 ----------
print("SAM 모델 로딩 중... (처음 실행 시 다운로드로 시간이 걸릴 수 있음)")
sam_model = SAM(SAM_MODEL_NAME)
print("로딩 완료.\n")


def yolo_bbox_to_xyxy(cx, cy, w, h, img_w, img_h):
    """YOLO 정규화 bbox(중심,폭,높이) -> 픽셀 좌표 xyxy로 변환"""
    x_center, y_center = cx * img_w, cy * img_h
    box_w, box_h = w * img_w, h * img_h
    x1 = x_center - box_w / 2
    y1 = y_center - box_h / 2
    x2 = x_center + box_w / 2
    y2 = y_center + box_h / 2
    return [x1, y1, x2, y2]


def mask_to_polygon(mask, img_w, img_h):
    """
    바이너리 마스크(numpy array) -> YOLO-seg 정규화 폴리곤 좌표 리스트로 변환.
    가장 큰 외곽선 하나만 사용(작은 노이즈 컨투어는 무시).
    """
    mask_uint8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if len(largest) < MIN_POLYGON_POINTS:
        return None

    # 점 개수를 줄여서 라벨 파일을 가볍게 (원본 형태는 크게 안 바뀌는 수준으로)
    epsilon = POLYGON_SIMPLIFY_EPSILON_RATIO * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    if len(approx) < MIN_POLYGON_POINTS:
        approx = largest  # 너무 단순화되면 단순화 이전 것 사용

    points = approx.reshape(-1, 2)
    normalized = []
    for x, y in points:
        normalized.append(x / img_w)
        normalized.append(y / img_h)
    return normalized


def process_split(images_dir, labels_dir, out_labels_dir):
    os.makedirs(out_labels_dir, exist_ok=True)
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))

    total = len(label_files)
    converted_boxes = 0
    failed_boxes = 0

    for idx, lbl_path in enumerate(label_files, 1):
        stem = os.path.splitext(os.path.basename(lbl_path))[0]

        # 이미지 파일 찾기 (확장자 다를 수 있음)
        img_path = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = os.path.join(images_dir, stem + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
        if img_path is None:
            print(f"[경고] 이미지 없음, 건너뜀: {stem}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"[경고] 이미지 로드 실패: {img_path}")
            continue
        img_h, img_w = img.shape[:2]

        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        if not lines:
            # negative(빈 라벨) 이미지는 그대로 빈 파일로 복사
            with open(os.path.join(out_labels_dir, stem + ".txt"), "w", encoding="utf-8") as out_f:
                pass
            continue

        bboxes_xyxy = []
        class_ids = []
        for line in lines:
            parts = line.split()
            cls_id = parts[0]
            cx, cy, w, h = map(float, parts[1:5])
            bboxes_xyxy.append(yolo_bbox_to_xyxy(cx, cy, w, h, img_w, img_h))
            class_ids.append(cls_id)

        # SAM에 bbox 프롬프트로 한 번에 여러 개 전달
        try:
            results = sam_model(img_path, bboxes=bboxes_xyxy, verbose=False)
        except Exception as e:
            print(f"[에러] SAM 추론 실패 ({stem}): {e}")
            failed_boxes += len(bboxes_xyxy)
            continue

        out_lines = []
        result = results[0]
        if result.masks is None:
            print(f"[경고] 마스크 생성 안 됨: {stem}")
            failed_boxes += len(bboxes_xyxy)
        else:
            masks_data = result.masks.data.cpu().numpy()  # (N, H, W)
            for cls_id, mask in zip(class_ids, masks_data):
                # 마스크 크기가 원본과 다를 수 있어 리사이즈
                mask_resized = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                polygon = mask_to_polygon(mask_resized, img_w, img_h)
                if polygon is None:
                    failed_boxes += 1
                    continue
                coords_str = " ".join(f"{v:.6f}" for v in polygon)
                out_lines.append(f"{cls_id} {coords_str}")
                converted_boxes += 1

        with open(os.path.join(out_labels_dir, stem + ".txt"), "w", encoding="utf-8") as out_f:
            out_f.write("\n".join(out_lines) + ("\n" if out_lines else ""))

        if idx % 50 == 0 or idx == total:
            print(f"  진행: {idx}/{total}  (변환 성공 bbox: {converted_boxes}, 실패: {failed_boxes})")

    return converted_boxes, failed_boxes


# ---------- 메인 실행 ----------
for target_dir in TARGET_DIRS:
    splits = SPLITS_PER_DIR[target_dir]
    print(f"\n===== {target_dir} 처리 시작 =====")
    for split in splits:
        images_dir = os.path.join(target_dir, split, "images")
        labels_dir = os.path.join(target_dir, split, "labels")
        out_labels_dir = os.path.join(target_dir, split, "labels_polygon")

        if not os.path.isdir(images_dir):
            print(f"[건너뜀] 폴더 없음: {images_dir}")
            continue

        print(f"\n--- split: {split} ---")
        converted, failed = process_split(images_dir, labels_dir, out_labels_dir)
        print(f"완료: {split} -> 변환 성공 {converted}개, 실패 {failed}개")
        print(f"결과 저장 위치: {out_labels_dir}")

print("\n전체 변환 완료.")
print("원본 bbox 라벨(labels/)은 그대로 보존되며, 결과는 labels_polygon/ 폴더에 새로 저장되었습니다.")
print("다음 단계: labels_polygon 결과를 무작위 샘플로 시각화 검수하세요.")
