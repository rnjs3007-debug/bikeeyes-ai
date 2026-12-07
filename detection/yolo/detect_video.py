"""
BikeEye - YOLO 모델 동영상 추론 스크립트
학습된 best.pt 모델로 동영상에서 객체(균열 등)를 탐지하고 결과를 저장/미리보기합니다.

사용법:
    python detect_video.py --video "영상경로.mp4"
    python detect_video.py --video "영상경로.mp4" --conf 0.4 --no-show
"""

import argparse
from ultralytics import YOLO


def run_video_detection(
    model_path: str,
    video_path: str,
    output_dir: str = "runs/detect/video_inference",
    conf_threshold: float = 0.25,
    show_live: bool = True,
    save_video: bool = True,
):
    # 모델 불러오기
    model = YOLO(model_path)
    print(f"모델 로드 완료: {model_path}")
    print(f"클래스 목록: {model.names}")

    # 동영상 추론 실행 (stream=True: 프레임 단위 처리로 메모리 절약)
    results = model.predict(
        source=video_path,
        conf=conf_threshold,
        save=save_video,
        show=show_live,
        project=output_dir,
        name="result",
        stream=True,
        line_width=2,
        show_labels=True,
        show_conf=True,
    )

    # stream=True는 제너레이터이므로 직접 순회해야 실제로 추론이 진행됨
    frame_count = 0
    for r in results:
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"{frame_count} 프레임 처리 중...")

    print(f"\n총 {frame_count} 프레임 처리 완료")
    if save_video:
        print(f"결과 저장 위치: {output_dir}/result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 동영상 객체 탐지")
    parser.add_argument(
        "--model",
        type=str,
        default=r"D:\Hanium_Bike_AI\retry_crack\runs\detect\finetune_0819\weights\best.pt",
        help="학습된 .pt 모델 경로",
    )
    parser.add_argument("--video", type=str, required=True, help="입력 동영상 경로")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold (기본 0.25)")
    parser.add_argument("--no-show", action="store_true", help="실시간 미리보기 창 끄기")
    parser.add_argument("--no-save", action="store_true", help="결과 동영상 저장 끄기")

    args = parser.parse_args()

    run_video_detection(
        model_path=args.model,
        video_path=args.video,
        conf_threshold=args.conf,
        show_live=not args.no_show,
        save_video=not args.no_save,
    )
