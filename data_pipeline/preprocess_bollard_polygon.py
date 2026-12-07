import os
import json
import csv
import random
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# 1. 경로 설정
# ============================================================

PROJECT_ROOT = Path(r"D:\Hanium_Bike_AI")

INPUT_ROOT = PROJECT_ROOT / "01_preprocessed" / "08_bollard"
IMAGE_DIR = INPUT_ROOT / "images"
LABEL_DIR = INPUT_ROOT / "label"

OUTPUT_ROOT = INPUT_ROOT / "processed"
OUTPUT_IMAGE_DIR = OUTPUT_ROOT / "images"
OUTPUT_MASK_DIR = OUTPUT_ROOT / "masks"
OUTPUT_CHECK_DIR = OUTPUT_ROOT / "label_check"
OUTPUT_LOG_DIR = OUTPUT_ROOT / "logs"

LOG_PATH = OUTPUT_LOG_DIR / "bollard_preprocess_log.csv"

# crop 설정
CROP_SIZE = 640

# BiSeNetV2 semantic mask class id
BACKGROUND_ID = 0
BOLLARD_ID = 2

# 동적 padding 설정
MIN_PADDING = 40
MAX_PADDING = 160
PADDING_RATIO = 0.3

# 너무 작은 polygon 제거 기준
MIN_POLYGON_AREA = 20

# test_mode=True이면 일부 파일만 테스트
TEST_MODE = False
TEST_LIMIT = 10

# 랜덤 고정
RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# ============================================================
# 2. 한글 경로 대응 이미지 읽기/저장 함수
# ============================================================

def imread_unicode(path: Path):
    """
    한글 경로에서도 이미지가 읽히도록 np.fromfile + cv2.imdecode 사용
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def imwrite_unicode(path: Path, image):
    """
    한글 경로에서도 이미지가 저장되도록 cv2.imencode + tofile 사용
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix
        success, encoded = cv2.imencode(ext, image)
        if success:
            encoded.tofile(str(path))
            return True
        return False
    except Exception:
        return False


# ============================================================
# 3. 유틸 함수
# ============================================================

def ensure_dirs():
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CHECK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LOG_DIR.mkdir(parents=True, exist_ok=True)


def find_matching_json(image_path: Path):
    """
    이미지 파일명과 매칭되는 JSON 찾기.
    예:
    abc.png -> abc.json
    """
    stem = image_path.stem

    candidates = [
        LABEL_DIR / f"{stem}.json",
        LABEL_DIR / f"{stem}_POLYGON.json",
        LABEL_DIR / f"{stem}_SEG.json",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # 혹시 label 폴더에 원본명 일부가 들어간 경우 대비
    json_files = list(LABEL_DIR.glob("*.json"))
    for json_file in json_files:
        if stem in json_file.stem or json_file.stem in stem:
            return json_file

    return None


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_bollard_polygons(json_data):
    """
    JSON에서 차량진입 억제용 말뚝 polygon 목록을 추출.
    업로드 샘플 구조:
    {
      "annotation": [
        {
          "label": "차량진입 억제용 말뚝",
          "label_type": "IMAGE_POLYGON",
          "segmentation": [{"x":..., "y":...}, ...]
        }
      ]
    }
    """
    polygons = []

    annotations = json_data.get("annotation", [])
    if not isinstance(annotations, list):
        return polygons

    for idx, ann in enumerate(annotations):
        label = ann.get("label", "")
        label_type = ann.get("label_type", "")
        seg = ann.get("segmentation", [])

        if label_type != "IMAGE_POLYGON":
            continue

        if not seg or not isinstance(seg, list):
            continue

        points = []

        for p in seg:
            if not isinstance(p, dict):
                continue

            if "x" not in p or "y" not in p:
                continue

            x = float(p["x"])
            y = float(p["y"])
            points.append([x, y])

        if len(points) < 3:
            continue

        points_np = np.array(points, dtype=np.float32)

        area = cv2.contourArea(points_np.astype(np.int32))
        if area < MIN_POLYGON_AREA:
            continue

        polygons.append({
            "annotation_index": idx,
            "label": label,
            "points": points_np,
            "area": area
        })

    return polygons


def polygon_bbox(points):
    xs = points[:, 0]
    ys = points[:, 1]

    x_min = float(np.min(xs))
    y_min = float(np.min(ys))
    x_max = float(np.max(xs))
    y_max = float(np.max(ys))

    return x_min, y_min, x_max, y_max


def calc_dynamic_padding(width, height):
    long_side = max(width, height)
    padding = int(long_side * PADDING_RATIO)
    padding = max(MIN_PADDING, min(padding, MAX_PADDING))

    # 객체가 crop 안에 들어오도록 padding 자동 축소
    max_pad_x = max(0, int((CROP_SIZE - width) / 2))
    max_pad_y = max(0, int((CROP_SIZE - height) / 2))
    available_padding = min(max_pad_x, max_pad_y)

    padding = min(padding, available_padding)
    padding = max(0, padding)

    return padding


def calc_crop_box_from_region(x_min, y_min, x_max, y_max, image_w, image_h):
    """
    polygon 외접 영역 기준으로 640x640 crop 위치 계산.
    객체가 최대한 중앙에 오도록 crop.
    """
    region_w = x_max - x_min
    region_h = y_max - y_min

    padding = calc_dynamic_padding(region_w, region_h)

    # padding을 반영한 영역 중심
    px_min = x_min - padding
    py_min = y_min - padding
    px_max = x_max + padding
    py_max = y_max + padding

    center_x = (px_min + px_max) / 2
    center_y = (py_min + py_max) / 2

    crop_x1 = int(round(center_x - CROP_SIZE / 2))
    crop_y1 = int(round(center_y - CROP_SIZE / 2))

    # 이미지 경계 보정
    crop_x1 = max(0, crop_x1)
    crop_y1 = max(0, crop_y1)

    if crop_x1 + CROP_SIZE > image_w:
        crop_x1 = max(0, image_w - CROP_SIZE)

    if crop_y1 + CROP_SIZE > image_h:
        crop_y1 = max(0, image_h - CROP_SIZE)

    crop_x2 = crop_x1 + CROP_SIZE
    crop_y2 = crop_y1 + CROP_SIZE

    return crop_x1, crop_y1, crop_x2, crop_y2, padding


def polygon_intersects_crop(points, crop_x1, crop_y1, crop_x2, crop_y2):
    """
    polygon이 crop 영역과 겹치는지 간단히 판단.
    bbox 기준으로 먼저 확인.
    """
    x_min, y_min, x_max, y_max = polygon_bbox(points)

    if x_max < crop_x1:
        return False
    if x_min > crop_x2:
        return False
    if y_max < crop_y1:
        return False
    if y_min > crop_y2:
        return False

    return True


def make_crop_and_mask(image, polygons, crop_box):
    """
    crop image와 semantic mask 생성.
    crop 안에 들어오는 모든 bollard polygon을 class 2로 채움.
    """
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_box

    image_h, image_w = image.shape[:2]

    # 원본 이미지가 crop_size보다 작을 가능성 대비
    crop = image[crop_y1:min(crop_y2, image_h), crop_x1:min(crop_x2, image_w)].copy()

    # 부족한 영역이 있으면 padding
    if crop.shape[0] != CROP_SIZE or crop.shape[1] != CROP_SIZE:
        padded = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        padded[:crop.shape[0], :crop.shape[1]] = crop
        crop = padded

    mask = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.uint8)

    included_count = 0

    for poly in polygons:
        points = poly["points"]

        if not polygon_intersects_crop(points, crop_x1, crop_y1, crop_x2, crop_y2):
            continue

        # crop 좌표계로 변환
        shifted = points.copy()
        shifted[:, 0] = shifted[:, 0] - crop_x1
        shifted[:, 1] = shifted[:, 1] - crop_y1

        # crop 영역 내부로 clip
        shifted[:, 0] = np.clip(shifted[:, 0], 0, CROP_SIZE - 1)
        shifted[:, 1] = np.clip(shifted[:, 1], 0, CROP_SIZE - 1)

        shifted_int = shifted.astype(np.int32)

        if len(shifted_int) >= 3:
            cv2.fillPoly(mask, [shifted_int], BOLLARD_ID)
            included_count += 1

    return crop, mask, included_count


def make_label_check(crop_image, mask):
    """
    검수용 overlay 이미지 생성.
    bollard mask 영역을 반투명으로 표시하고 외곽선을 그림.
    """
    overlay = crop_image.copy()

    bollard_area = (mask == BOLLARD_ID)

    # class 2 영역을 빨간색 계열로 표시
    color_layer = np.zeros_like(crop_image)
    color_layer[bollard_area] = (0, 0, 255)

    overlay = cv2.addWeighted(overlay, 0.75, color_layer, 0.25, 0)

    # contour 표시
    binary = np.where(mask == BOLLARD_ID, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)

    return overlay


def get_image_files():
    exts = [".png", ".jpg", ".jpeg", ".bmp"]
    files = []
    for ext in exts:
        files.extend(IMAGE_DIR.glob(f"*{ext}"))
        files.extend(IMAGE_DIR.glob(f"*{ext.upper()}"))
    return sorted(files)


# ============================================================
# 4. 메인 전처리
# ============================================================

def main():
    ensure_dirs()

    image_files = get_image_files()

    if TEST_MODE:
        image_files = image_files[:TEST_LIMIT]

    print(f"이미지 개수: {len(image_files)}")
    print(f"입력 이미지 폴더: {IMAGE_DIR}")
    print(f"입력 라벨 폴더: {LABEL_DIR}")
    print(f"출력 폴더: {OUTPUT_ROOT}")

    log_rows = []
    global_image_index = 1
    total_crop_count = 0

    for image_path in image_files:
        original_image_name = image_path.name

        try:
            json_path = find_matching_json(image_path)

            if json_path is None:
                log_rows.append({
                    "status": "json_not_found",
                    "original_image": original_image_name,
                    "json_file": "",
                    "new_file_prefix": "",
                    "crop_file": "",
                    "mask_file": "",
                    "check_file": "",
                    "annotation_index": "",
                    "crop_x1": "",
                    "crop_y1": "",
                    "crop_x2": "",
                    "crop_y2": "",
                    "padding": "",
                    "num_polygons_in_crop": ""
                })
                print(f"[JSON 없음] {original_image_name}")
                continue

            image = imread_unicode(image_path)

            if image is None:
                log_rows.append({
                    "status": "image_read_fail",
                    "original_image": original_image_name,
                    "json_file": json_path.name,
                    "new_file_prefix": "",
                    "crop_file": "",
                    "mask_file": "",
                    "check_file": "",
                    "annotation_index": "",
                    "crop_x1": "",
                    "crop_y1": "",
                    "crop_x2": "",
                    "crop_y2": "",
                    "padding": "",
                    "num_polygons_in_crop": ""
                })
                print(f"[이미지 읽기 실패] {original_image_name}")
                continue

            image_h, image_w = image.shape[:2]

            json_data = load_json(json_path)
            polygons = parse_bollard_polygons(json_data)

            if len(polygons) == 0:
                log_rows.append({
                    "status": "no_polygon",
                    "original_image": original_image_name,
                    "json_file": json_path.name,
                    "new_file_prefix": "",
                    "crop_file": "",
                    "mask_file": "",
                    "check_file": "",
                    "annotation_index": "",
                    "crop_x1": "",
                    "crop_y1": "",
                    "crop_x2": "",
                    "crop_y2": "",
                    "padding": "",
                    "num_polygons_in_crop": ""
                })
                print(f"[polygon 없음] {original_image_name}")
                continue

            file_prefix = f"bollard_{global_image_index:06d}"
            crop_index = 1

            # annotation마다 crop 생성
            for poly in polygons:
                x_min, y_min, x_max, y_max = polygon_bbox(poly["points"])

                crop_x1, crop_y1, crop_x2, crop_y2, padding = calc_crop_box_from_region(
                    x_min, y_min, x_max, y_max, image_w, image_h
                )

                crop_box = (crop_x1, crop_y1, crop_x2, crop_y2)

                crop_image, crop_mask, included_count = make_crop_and_mask(
                    image=image,
                    polygons=polygons,
                    crop_box=crop_box
                )

                # mask에 실제 객체가 없으면 저장하지 않음
                if included_count == 0 or np.sum(crop_mask == BOLLARD_ID) == 0:
                    log_rows.append({
                        "status": "empty_mask_skip",
                        "original_image": original_image_name,
                        "json_file": json_path.name,
                        "new_file_prefix": file_prefix,
                        "crop_file": "",
                        "mask_file": "",
                        "check_file": "",
                        "annotation_index": poly["annotation_index"],
                        "crop_x1": crop_x1,
                        "crop_y1": crop_y1,
                        "crop_x2": crop_x2,
                        "crop_y2": crop_y2,
                        "padding": padding,
                        "num_polygons_in_crop": included_count
                    })
                    continue

                output_name = f"{file_prefix}_crop_{crop_index:03d}.png"

                image_out_path = OUTPUT_IMAGE_DIR / output_name
                mask_out_path = OUTPUT_MASK_DIR / output_name
                check_out_path = OUTPUT_CHECK_DIR / output_name.replace(".png", "_check.png")

                check_image = make_label_check(crop_image, crop_mask)

                image_saved = imwrite_unicode(image_out_path, crop_image)
                mask_saved = imwrite_unicode(mask_out_path, crop_mask)
                check_saved = imwrite_unicode(check_out_path, check_image)

                status = "ok" if image_saved and mask_saved and check_saved else "save_fail"

                log_rows.append({
                    "status": status,
                    "original_image": original_image_name,
                    "json_file": json_path.name,
                    "new_file_prefix": file_prefix,
                    "crop_file": output_name,
                    "mask_file": output_name,
                    "check_file": check_out_path.name,
                    "annotation_index": poly["annotation_index"],
                    "crop_x1": crop_x1,
                    "crop_y1": crop_y1,
                    "crop_x2": crop_x2,
                    "crop_y2": crop_y2,
                    "padding": padding,
                    "num_polygons_in_crop": included_count
                })

                if status == "ok":
                    total_crop_count += 1
                    print(f"[완료] {output_name} / 포함 polygon: {included_count}")

                crop_index += 1

            global_image_index += 1

        except Exception as e:
            log_rows.append({
                "status": f"error: {str(e)}",
                "original_image": original_image_name,
                "json_file": "",
                "new_file_prefix": "",
                "crop_file": "",
                "mask_file": "",
                "check_file": "",
                "annotation_index": "",
                "crop_x1": "",
                "crop_y1": "",
                "crop_x2": "",
                "crop_y2": "",
                "padding": "",
                "num_polygons_in_crop": ""
            })
            print(f"[오류] {original_image_name} / {e}")

    # 로그 저장
    fieldnames = [
        "status",
        "original_image",
        "json_file",
        "new_file_prefix",
        "crop_file",
        "mask_file",
        "check_file",
        "annotation_index",
        "crop_x1",
        "crop_y1",
        "crop_x2",
        "crop_y2",
        "padding",
        "num_polygons_in_crop"
    ]

    with open(LOG_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in log_rows:
            writer.writerow(row)

    print("==========================================")
    print("bollard polygon 전처리 완료")
    print(f"생성 crop 수: {total_crop_count}")
    print(f"이미지 저장: {OUTPUT_IMAGE_DIR}")
    print(f"마스크 저장: {OUTPUT_MASK_DIR}")
    print(f"검수 이미지 저장: {OUTPUT_CHECK_DIR}")
    print(f"로그 저장: {LOG_PATH}")
    print("==========================================")


if __name__ == "__main__":
    main()