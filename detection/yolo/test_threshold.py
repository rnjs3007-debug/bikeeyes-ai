import os
import cv2
from ultralytics import YOLO

model_path = r"D:\Hanium_Bike_AI\retry_crack\runs\detect\train_4class_no_crack\weights\best.pt"

source_dir = r"C:\Users\ai\Desktop\AR\260818\8.14(test_images)"

output_dir = r"C:\Users\ai\Desktop\AR\260818\8.14(result_threshold)"

detected_dir = os.path.join(output_dir, "detected_only")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(detected_dir, exist_ok=True)

model = YOLO(model_path)

results = model.predict(
    source=source_dir,
    conf=0.01,
    imgsz=640,
    save=False,
    verbose=False,
    stream=True
)

for result in results:

    image = result.orig_img.copy()

    detected_count = 0

    for box in result.boxes:

        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[cls_id]

        # 클래스별 threshold
        if class_name == "manhole":
            threshold = 0.70

        elif class_name == "bollard":
            threshold = 0.40

        else:
            threshold = 0.25

        # confidence 기준 미달이면 제외
        if confidence < threshold:
            continue

        # 실제 인정된 객체 개수
        detected_count += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"{class_name} {confidence:.2f}"

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    filename = os.path.basename(result.path)

    # 객체가 하나라도 검출된 이미지만 저장
    if detected_count > 0:

        save_path = os.path.join(
            detected_dir,
            filename
        )

        cv2.imwrite(save_path, image)

        print(
            f"객체 검출: {filename} "
            f"({detected_count}개)"
        )

print("\n객체가 검출된 이미지 분류 완료")

print(
    "확인 폴더:",
    detected_dir
)