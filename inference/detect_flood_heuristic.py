"""
BikeEye - 물웅덩이(flood_area) 규칙 기반 탐지 스크립트 (Classical CV Heuristic)

*** 주의 ***
이 스크립트는 딥러닝 모델이 아닙니다.
질감(텍스처)과 채도(Saturation) 특징을 이용한 규칙 기반 후처리이며,
발표/논문에서는 YOLO 등 모델 탐지 결과와 반드시 구분해서 설명해야 합니다.

탐지 원리:
  1) 노면은 질감(요철)이 있지만, 물웅덩이는 하늘/주변을 반사해서 표면이 매끈함
     -> 국소 영역의 라플라시안 에너지(질감 정도)가 낮으면 후보
  2) 물웅덩이는 하늘 반사로 채도(Saturation)가 낮고 밝기가 균일한 경우가 많음
     -> HSV 채도가 낮은 영역도 후보에 포함
  3) 두 조건을 결합(AND)한 마스크에서 윤곽선을 찾아
     일정 크기 이상인 것만 박스로 표시

사용법:
    python detect_flood_heuristic.py --video "영상경로.mp4"
    python detect_flood_heuristic.py --video "영상경로.mp4" --texture-thresh 15 --sat-thresh 70
"""

import argparse
import cv2
import numpy as np


def build_flood_mask(frame, block_size=21, texture_thresh=10.0, sat_thresh=60):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    # 라플라시안(2차 미분)으로 질감(엣지) 정도를 구하고,
    # 박스 필터로 국소 영역의 평균 에너지를 계산 (nested loop 없이 벡터 연산으로 빠르게 처리)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    local_energy = cv2.boxFilter(lap ** 2, -1, (block_size, block_size), normalize=True)

    texture_map = np.where(local_energy < texture_thresh, 255, 0).astype(np.uint8)
    sat_map = np.where(sat < sat_thresh, 255, 0).astype(np.uint8)

    # 두 조건 결합 (매끈함 AND 채도 낮음)
    combined = cv2.bitwise_and(texture_map, sat_map)

    # 노이즈 제거 + 인접 영역 뭉치기
    kernel = np.ones((15, 15), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    return combined


def detect_and_draw(frame, min_area=3000, color=(0, 165, 255),
                     texture_thresh=10.0, sat_thresh=60):
    mask = build_flood_mask(frame, texture_thresh=texture_thresh, sat_thresh=sat_thresh)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame, "flood_area (heuristic)", (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )
    return frame


def run(video_path, output_path=None, show_live=True, save_video=True,
        min_area=3000, texture_thresh=10.0, sat_thresh=60):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_video:
        if output_path is None:
            output_path = "flood_heuristic_result.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    print("참고: 이 결과는 딥러닝 모델이 아닌 규칙 기반(heuristic) 후처리입니다.")
    print(f"파라미터 - texture_thresh={texture_thresh}, sat_thresh={sat_thresh}, min_area={min_area}")

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        annotated = detect_and_draw(
            frame, min_area=min_area,
            texture_thresh=texture_thresh, sat_thresh=sat_thresh,
        )

        if writer is not None:
            writer.write(annotated)
        if show_live:
            cv2.imshow("Flood Area Heuristic Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if frame_count % 30 == 0:
            print(f"{frame_count} 프레임 처리 중...")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\n총 {frame_count} 프레임 처리 완료")
    if save_video:
        print(f"결과 저장 위치: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="물웅덩이(flood_area) 규칙 기반 탐지")
    parser.add_argument("--video", type=str, required=True, help="입력 동영상 경로")
    parser.add_argument("--output", type=str, default=None, help="결과 저장 경로 (mp4)")
    parser.add_argument("--min-area", type=int, default=3000, help="최소 박스 면적 (작을수록 노이즈도 잡힘)")
    parser.add_argument("--texture-thresh", type=float, default=10.0,
                         help="질감 임계값 (낮을수록 더 매끈한 표면만 후보로 인정, 기본 10.0)")
    parser.add_argument("--sat-thresh", type=int, default=60,
                         help="채도 임계값 (낮을수록 더 색빠진 영역만 후보로 인정, 기본 60)")
    parser.add_argument("--no-show", action="store_true", help="실시간 미리보기 끄기")
    parser.add_argument("--no-save", action="store_true", help="결과 저장 끄기")

    args = parser.parse_args()

    run(
        video_path=args.video,
        output_path=args.output,
        show_live=not args.no_show,
        save_video=not args.no_save,
        min_area=args.min_area,
        texture_thresh=args.texture_thresh,
        sat_thresh=args.sat_thresh,
    )
