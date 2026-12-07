import os
import json
import cv2
import numpy as np


# ==============================
# 1. 확인할 폴더 경로 설정
# ==============================
folder_path = r"D:\ai\crack_images\Training\test"

# 결과 저장 폴더
result_folder = os.path.join(folder_path, "label_check_result")
os.makedirs(result_folder, exist_ok=True)


# ==============================
# 2. 이미지 파일 목록 가져오기
# ==============================
image_files = [
    file for file in os.listdir(folder_path)
    if file.lower().endswith((".png", ".jpg", ".jpeg"))
]

print(f"총 이미지 개수: {len(image_files)}")


# ==============================
# 3. 이미지별 JSON 라벨 확인
# ==============================
for image_file in image_files:
    image_path = os.path.join(folder_path, image_file)

    file_name_without_ext = os.path.splitext(image_file)[0]

    possible_json_files = [
        file_name_without_ext + ".json",
        file_name_without_ext + "_PLINE.json"
    ]

    json_path = None

    for json_file in possible_json_files:
        temp_json_path = os.path.join(folder_path, json_file)
        if os.path.exists(temp_json_path):
            json_path = temp_json_path
            break

    if json_path is None:
        print(f"[JSON 없음] {image_file}")
        continue

    # 한글 경로 대응 이미지 읽기
    image = cv2.imdecode(
        np.fromfile(image_path, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        print(f"[이미지 읽기 실패] {image_file}")
        continue

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    category_map = {}

    for category in data.get("categories", []):
        category_map[category["id"]] = category["name"]

    annotation_count = 0

    # ==============================
    # 4. 라벨 polyline + ID 표시
    # ==============================
    for ann in data.get("annotations", []):
        category_id = ann.get("category_id")
        category_name = category_map.get(category_id, "Unknown")

        # JSON 안의 annotations 마지막 id 값
        annotation_id = ann.get("id", "no_id")

        polyline_list = ann.get("polyline", [])

        for polyline in polyline_list:
            points = []

            for i in range(0, len(polyline), 2):
                x = int(polyline[i])
                y = int(polyline[i + 1])
                points.append((x, y))

            if len(points) < 2:
                continue

            annotation_count += 1

            # 빨간 선으로 라벨 표시
            for i in range(len(points) - 1):
                cv2.line(
                    image,
                    points[i],
                    points[i + 1],
                    (0, 0, 255),
                    3
                )

            # 시작점 표시
            cv2.circle(image, points[0], 6, (255, 0, 0), -1)

            # 표시할 텍스트
            display_text = f"{category_name} ID:{annotation_id}"

            # ID 위치가 이미지 밖으로 나가지 않도록 조정
            text_x = points[0][0]
            text_y = points[0][1] - 10

            if text_y < 20:
                text_y = points[0][1] + 25

            # 가독성을 위한 검은 배경
            cv2.putText(
                image,
                display_text,
                (text_x + 2, text_y + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                3
            )

            # 노란색 글씨
            cv2.putText(
                image,
                display_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

    # ==============================
    # 5. 이미지 상단 정보 표시
    # ==============================
    info_text = f"Annotations: {annotation_count}"

    cv2.putText(
        image,
        info_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        4
    )

    cv2.putText(
        image,
        info_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # ==============================
    # 6. 결과 이미지 저장
    # ==============================
    save_path = os.path.join(result_folder, image_file)

    # 한글 경로 대응 저장
    ext = os.path.splitext(save_path)[1]
    result, encoded_img = cv2.imencode(ext, image)

    if result:
        encoded_img.tofile(save_path)
        print(f"[완료] {image_file} / 라벨 개수: {annotation_count}")
    else:
        print(f"[저장 실패] {image_file}")


print("================================")
print("전체 라벨 확인 이미지 저장 완료")
print(f"저장 위치: {result_folder}")
print("================================")