"""
finetune_4class_no_crack 폴더 루트에 4클래스용 data.yaml을 생성한다.
nc=4, names=['manhole', 'pothole', 'flood_area', 'bollard']
"""

import os

ROOT = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704\use\finetune_4class_no_crack"

content = (
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "nc: 4\n"
    "names: ['manhole', 'pothole', 'flood_area', 'bollard']\n"
)

yaml_path = os.path.join(ROOT, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(content)

print(f"생성 완료: {yaml_path}")
print(content)
