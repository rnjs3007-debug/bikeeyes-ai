from ultralytics import YOLO

model = YOLO(r"D:\Hanium_Bike_AI\07_results\yolo_train\yolov8m_e30_img640\weights\best.pt")

model.predict(
    source=r"D:\Hanium_Bike_AI\real_file_phone\video\20260606_175204.mp4",
    conf=0.25,
    save=True,
    show=True,
    imgsz=640
)