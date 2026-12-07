"""
BikeEyes YOLO 추론 결과 JSON 변환 예시 코드

목적:
- 서버에 저장된 노면 이미지 1장을 YOLO 모델로 단독 추론
- 탐지 결과에서 class_id, class_name, confidence, bbox 좌표를 추출
- FastAPI 서버/DB 저장 연동 전에 사용할 수 있는 JSON 형태로 변환

주의:
- 본 코드는 앱·서버 최종 연동 완료 코드가 아니라, AI 탐지 결과 후처리 및 저장 연동 준비용 예시 코드임.
- model_path, image_path, gps, sensor 값은 실제 프로젝트 환경에 맞게 수정해야 함.
"""

from ultralytics import YOLO
from datetime import datetime
import json
from pathlib import Path



CLASS_NAMES = {
    0: "manhole",
    1: "pothole",
    2: "flood_area",
    3: "bollard",
    4: "crack",
}

def run_yolo_inference(
    model_path: str,
    image_path: str,
    confidence_threshold: float = 0.25,
) -> list[dict]:
    

    model = YOLO(model_path)
    results = model.predict(
        source=image_path,
        conf=confidence_threshold,
        imgsz=640,
        save=False,
        verbose=False,
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            x_min, y_min, x_max, y_max = box.xyxy[0].tolist()

            detection = {
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, "unknown"),
                "confidence": round(confidence, 4),
                "bbox": {
                    "x_min": round(x_min, 2),
                    "y_min": round(y_min, 2),
                    "x_max": round(x_max, 2),
                    "y_max": round(y_max, 2),
                },
            }

            detections.append(detection)

    return detections


def build_bikeeyes_detection_json(
    image_path: str,
    detections: list[dict],
    gps: dict,
    sensor: dict,
) -> dict:
   

    return {
        "project": "BikeEyes",
        "event_type": "road_risk_detection",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image": {
            "file_name": Path(image_path).name,
            "file_path": image_path,
        },
        "gps": {
            "latitude": gps.get("latitude"),
            "longitude": gps.get("longitude"),
            "accuracy_m": gps.get("accuracy_m"),
        },
        "sensor": {
            "accelerometer": {
                "x": sensor.get("acc_x"),
                "y": sensor.get("acc_y"),
                "z": sensor.get("acc_z"),
            },
            "gyroscope": {
                "x": sensor.get("gyro_x"),
                "y": sensor.get("gyro_y"),
                "z": sensor.get("gyro_z"),
            },
        },
        "ai_result": {
            "model_name": "YOLOv8m",
            "inference_status": "success",
            "detections_count": len(detections),
            "detections": detections,
        },
    }


def main():
    # 실제 경로로 수정해서 사용
    model_path = r"D:\Hanium_Bike_AI\models\best.pt"
    image_path = r"D:\Hanium_Bike_AI\test_images\road_sample_001.jpg"

    # 앱에서 함께 전달되는 값이라고 가정한 예시 데이터
    gps = {
        "latitude": 35.0,
        "longitude": 128.0,
        "accuracy_m": 8.5,
    }

    sensor = {
        "acc_x": 0.12,
        "acc_y": -0.03,
        "acc_z": 9.81,
        "gyro_x": 0.002,
        "gyro_y": -0.001,
        "gyro_z": 0.006,
    }

    detections = run_yolo_inference(
        model_path=model_path,
        image_path=image_path,
        confidence_threshold=0.25,
    )

    detection_json = build_bikeeyes_detection_json(
        image_path=image_path,
        detections=detections,
        gps=gps,
        sensor=sensor,
    )

    print(json.dumps(detection_json, ensure_ascii=False, indent=2))

    output_path = Path("bikeeyes_yolo_detection_result.json")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(detection_json, f, ensure_ascii=False, indent=2)

    print(f"\nJSON 저장 완료: {output_path.resolve()}")


if __name__ == "__main__":
    main()
