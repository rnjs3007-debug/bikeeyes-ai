import json
import random
from pathlib import Path
from datetime import datetime

from PIL import Image


# ============================================================
# 0. 기본 설명
# ============================================================
"""
AI Hub 자전거도로 이상 이미지 데이터 전처리 핵심 코드

입력 구조:
D:/Hanium_Bike_AI/04_split/
├── train/
│   ├── 00_manhole/
│   │   ├── images/
│   │   └── annotations_json/
│   └── ...
├── val/
└── test/

출력 구조:
D:/Hanium_Bike_AI/05_datasets/YOLO_GUI_640_TEST_30/
├── images/
│   └── test/
├── labels/
│   └── test/
├── data.yaml
└── preprocess_report.txt

중요:
- 04_split 원본 데이터는 읽기만 합니다.
- 원본 images, annotations_json, labels 폴더는 수정하지 않습니다.
- 결과는 05_datasets 아래 새 폴더에 생성합니다.
"""


# ============================================================
# 1. 설정 파일 읽기
# ============================================================

def load_class_config(config_path):
    """
    class_map.json 파일을 읽습니다.

    class_map.json 구조:
    {
      "classes": {...},
      "folder_alias": {...},
      "label_alias": {...}
    }
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"class_map.json 파일을 찾을 수 없습니다: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    classes = config.get("classes", {})
    folder_alias = config.get("folder_alias", {})
    label_alias = config.get("label_alias", {})

    if not classes:
        raise ValueError("class_map.json 안에 classes 정보가 없습니다.")

    if not folder_alias:
        raise ValueError("class_map.json 안에 folder_alias 정보가 없습니다.")

    if not label_alias:
        raise ValueError("class_map.json 안에 label_alias 정보가 없습니다.")

    return classes, folder_alias, label_alias


# ============================================================
# 2. AI Hub JSON 읽기
# ============================================================

def load_aihub_json(json_path):
    """
    AI Hub JSON 파일을 읽습니다.

    일부 AI Hub JSON 파일은 utf-8이 아니라 cp949/euc-kr로 저장된 경우가 있습니다.
    따라서 여러 인코딩을 순서대로 시도합니다.
    """
    json_path = Path(json_path)

    if not json_path.exists():
        raise FileNotFoundError(f"JSON 파일을 찾을 수 없습니다: {json_path}")

    encodings = ["utf-8", "utf-8-sig", "cp949", "euc-kr"]

    last_error = None

    for encoding in encodings:
        try:
            with open(json_path, "r", encoding=encoding) as f:
                data = json.load(f)
            return data

        except UnicodeDecodeError as e:
            last_error = e
            continue

        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 형식 오류입니다: {json_path} | {str(e)}")

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"지원한 인코딩으로 JSON 파일을 읽을 수 없습니다: {json_path} | 마지막 오류: {last_error}"
    )


def get_image_info(data):
    """
    JSON에서 이미지 정보를 가져옵니다.

    현재 확인된 JSON 구조:
    {
      "images": {
        "filename": "...png",
        "width": 1920,
        "height": 1080
      }
    }
    """
    image_info = data.get("images", {})

    filename = image_info.get("filename")
    width = image_info.get("width")
    height = image_info.get("height")

    if filename is None:
        raise ValueError("JSON 안에 images.filename 정보가 없습니다.")

    if width is None or height is None:
        raise ValueError("JSON 안에 images.width 또는 images.height 정보가 없습니다.")

    return str(filename), int(width), int(height)


def get_annotations(data):
    """
    JSON에서 annotation 목록을 가져옵니다.

    현재 확인된 JSON 구조:
    {
      "annotation": [
        {
          "label": "12.맨홀",
          "bbox": [x, y, width, height]
        }
      ]
    }
    """
    annotations = data.get("annotation", [])

    if not annotations:
        raise ValueError("annotation 목록이 비어 있습니다.")

    return annotations


# ============================================================
# 3. 클래스명 변환
# ============================================================

def normalize_label(raw_label, label_alias):
    """
    AI Hub 원본 label을 우리 프로젝트 클래스명으로 변환합니다.

    예:
    "12.맨홀" -> "manhole"
    "26. 포트홀" -> "pothole"
    "27.침수구간(웅덩이)" -> "flood_area"
    "16.쓰레기(쓰레기더미)" -> "trash_pile"
    """
    raw_label = str(raw_label).strip()

    # 1차: 원문 그대로 검색
    if raw_label in label_alias:
        return label_alias[raw_label]

    # 2차: 번호 뒤 공백 제거
    # 예: "26. 포트홀" -> "26.포트홀"
    compact_label = raw_label.replace(". ", ".")
    if compact_label in label_alias:
        return label_alias[compact_label]

    # 3차: 전체 공백 제거
    # 예: "27. 침수구간(웅덩이)" -> "27.침수구간(웅덩이)"
    no_space_label = raw_label.replace(" ", "")
    if no_space_label in label_alias:
        return label_alias[no_space_label]

    raise ValueError(f"지원하지 않는 JSON label입니다: {raw_label}")


def get_class_name_from_folder(folder_name, folder_alias):
    """
    폴더명에서 클래스명을 가져옵니다.

    예:
    "00_manhole" -> "manhole"
    """
    folder_name = str(folder_name).strip()

    if folder_name in folder_alias:
        return folder_alias[folder_name]

    raise ValueError(f"지원하지 않는 클래스 폴더명입니다: {folder_name}")


# ============================================================
# 4. 여러 bbox 중 가장 큰 bbox 선택
# ============================================================

def select_largest_bbox_annotation(annotations):
    """
    annotation이 여러 개일 경우 bbox 면적이 가장 큰 것 1개만 선택합니다.

    bbox 형식:
    [x, y, width, height]
    """
    valid_items = []

    for ann in annotations:
        label = ann.get("label")
        bbox = ann.get("bbox")

        if label is None:
            continue

        if bbox is None:
            continue

        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        try:
            x = float(bbox[0])
            y = float(bbox[1])
            w = float(bbox[2])
            h = float(bbox[3])
        except Exception:
            continue

        if w <= 0 or h <= 0:
            continue

        area = w * h

        valid_items.append({
            "label": label,
            "bbox": [x, y, w, h],
            "area": area
        })

    if not valid_items:
        raise ValueError("사용 가능한 bbox가 없습니다.")

    largest = max(valid_items, key=lambda item: item["area"])

    return largest


# ============================================================
# 5. 이미지 파일 찾기
# ============================================================

def find_image_path(image_dir, filename_from_json, json_path):
    """
    이미지 파일을 찾습니다.

    일부 AI Hub JSON은 images.filename 값과 실제 이미지 파일명이 다를 수 있습니다.
    따라서 아래 순서로 찾습니다.

    1순위: JSON 내부 images.filename 그대로 찾기
    2순위: JSON 파일명 stem과 같은 이미지 찾기
    3순위: _w, _aug 앞부분 기준으로 유사 이미지 찾기
    """
    image_dir = Path(image_dir)
    json_path = Path(json_path)

    if not image_dir.exists():
        raise FileNotFoundError(f"images 폴더를 찾을 수 없습니다: {image_dir}")

    # 1. JSON 안 filename 그대로 찾기
    candidate = image_dir / filename_from_json
    if candidate.exists():
        return candidate

    # 2. JSON 파일명 stem 기준으로 확장자만 바꿔서 찾기
    json_stem = json_path.stem
    extensions = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]

    for ext in extensions:
        candidate = image_dir / f"{json_stem}{ext}"
        if candidate.exists():
            return candidate

    # 3. JSON filename의 stem 기준으로 확장자만 바꿔서 찾기
    filename_stem = Path(filename_from_json).stem

    for ext in extensions:
        candidate = image_dir / f"{filename_stem}{ext}"
        if candidate.exists():
            return candidate

    # 4. _w 앞부분 기준으로 유사 이미지 찾기
    # 예:
    # JSON: 20210823_173304_우천_오후_1008__w0019.json
    # 이미지 후보: 20210823_173304_우천_오후_1008_....png
    base_stem = json_stem

    if "_w" in base_stem:
        base_stem = base_stem.split("_w")[0]

    if "_aug" in base_stem:
        base_stem = base_stem.split("_aug")[0]

    if base_stem:
        possible_images = []
        for pattern in [
            f"{base_stem}*.png",
            f"{base_stem}*.jpg",
            f"{base_stem}*.jpeg",
            f"{base_stem}*.PNG",
            f"{base_stem}*.JPG",
            f"{base_stem}*.JPEG"
        ]:
            possible_images.extend(image_dir.glob(pattern))

        if possible_images:
            return possible_images[0]

    # 5. filename_from_json도 _w, _aug 기준으로 다시 찾기
    base_stem_2 = filename_stem

    if "_w" in base_stem_2:
        base_stem_2 = base_stem_2.split("_w")[0]

    if "_aug" in base_stem_2:
        base_stem_2 = base_stem_2.split("_aug")[0]

    if base_stem_2:
        possible_images = []
        for pattern in [
            f"{base_stem_2}*.png",
            f"{base_stem_2}*.jpg",
            f"{base_stem_2}*.jpeg",
            f"{base_stem_2}*.PNG",
            f"{base_stem_2}*.JPG",
            f"{base_stem_2}*.JPEG"
        ]:
            possible_images.extend(image_dir.glob(pattern))

        if possible_images:
            return possible_images[0]

    raise FileNotFoundError(
        f"이미지 파일을 찾을 수 없습니다. "
        f"JSON filename={filename_from_json}, JSON file={json_path.name}, image_dir={image_dir}"
    )


# ============================================================
# 6. bbox 중심 crop 영역 계산
# ============================================================

def calculate_crop_box(bbox, image_width, image_height, crop_size):
    """
    bbox 중심을 기준으로 crop 영역을 계산합니다.

    방식:
    - bbox 중심을 기준으로 crop_size x crop_size 영역 생성
    - 이미지 밖으로 나가면 crop 영역을 이미지 안쪽으로 이동
    - padding은 사용하지 않음
    """
    x, y, w, h = bbox

    if image_width < crop_size or image_height < crop_size:
        raise ValueError(
            f"이미지 크기({image_width}x{image_height})가 crop 크기({crop_size})보다 작습니다."
        )

    center_x = x + w / 2
    center_y = y + h / 2

    crop_x1 = center_x - crop_size / 2
    crop_y1 = center_y - crop_size / 2

    # 왼쪽 / 위쪽 보정
    if crop_x1 < 0:
        crop_x1 = 0

    if crop_y1 < 0:
        crop_y1 = 0

    # 오른쪽 / 아래쪽 보정
    if crop_x1 + crop_size > image_width:
        crop_x1 = image_width - crop_size

    if crop_y1 + crop_size > image_height:
        crop_y1 = image_height - crop_size

    crop_x2 = crop_x1 + crop_size
    crop_y2 = crop_y1 + crop_size

    return (
        int(round(crop_x1)),
        int(round(crop_y1)),
        int(round(crop_x2)),
        int(round(crop_y2))
    )


# ============================================================
# 7. crop 이후 bbox 좌표 재계산
# ============================================================

def recalculate_bbox_after_crop(bbox, crop_box):
    """
    원본 이미지 기준 bbox를 crop 이미지 기준 bbox로 재계산합니다.

    원본 bbox:
    [x, y, width, height]

    crop_box:
    [crop_x1, crop_y1, crop_x2, crop_y2]
    """
    x, y, w, h = bbox
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_box

    old_x1 = x
    old_y1 = y
    old_x2 = x + w
    old_y2 = y + h

    # crop 영역 안쪽으로 bbox를 자릅니다.
    new_x1 = max(old_x1, crop_x1) - crop_x1
    new_y1 = max(old_y1, crop_y1) - crop_y1
    new_x2 = min(old_x2, crop_x2) - crop_x1
    new_y2 = min(old_y2, crop_y2) - crop_y1

    new_w = new_x2 - new_x1
    new_h = new_y2 - new_y1

    if new_w <= 0 or new_h <= 0:
        raise ValueError("crop 이후 bbox가 사라졌습니다.")

    return [new_x1, new_y1, new_w, new_h]


# ============================================================
# 8. YOLO txt 형식으로 변환
# ============================================================

def bbox_to_yolo_format(class_id, bbox, image_size):
    """
    crop 이미지 기준 bbox를 YOLO 형식으로 변환합니다.

    YOLO 형식:
    class_id center_x center_y width height

    모든 좌표는 0~1 사이로 정규화합니다.
    """
    x, y, w, h = bbox

    cx = x + w / 2
    cy = y + h / 2

    yolo_cx = cx / image_size
    yolo_cy = cy / image_size
    yolo_w = w / image_size
    yolo_h = h / image_size

    values = [yolo_cx, yolo_cy, yolo_w, yolo_h]

    for value in values:
        if value < 0 or value > 1:
            raise ValueError(f"YOLO 정규화 좌표가 0~1 범위를 벗어났습니다: {values}")

    return f"{class_id} {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}"


# ============================================================
# 9. 이미지 1장 + JSON 1개 처리
# ============================================================

def process_one_json(
    json_path,
    image_dir,
    output_image_path,
    output_label_path,
    config_path,
    folder_class_name=None,
    crop_size=640,
    save_yolo=True
    
):
    """
    JSON 1개와 이미지 1장을 처리합니다.

    처리 순서:
    1. JSON 읽기
    2. 이미지 정보 가져오기
    3. annotation 목록 가져오기
    4. 가장 큰 bbox 1개 선택
    5. JSON label을 class_id로 변환
    6. bbox 중심 crop
    7. crop 이후 bbox 재계산
    8. crop 이미지 저장
    9. YOLO txt 저장
    """
    classes, folder_alias, label_alias = load_class_config(config_path)

    json_path = Path(json_path)
    image_dir = Path(image_dir)
    output_image_path = Path(output_image_path)
    output_label_path = Path(output_label_path)

    data = load_aihub_json(json_path)

    filename, json_width, json_height = get_image_info(data)
    annotations = get_annotations(data)

    selected = select_largest_bbox_annotation(annotations)

    raw_label = selected["label"]
    bbox = selected["bbox"]

    json_class_name = normalize_label(raw_label, label_alias)

    if json_class_name not in classes:
        raise ValueError(f"class_map의 classes에 없는 클래스명입니다: {json_class_name}")

    class_mismatch = False
    if folder_class_name is not None and folder_class_name != json_class_name:
        class_mismatch = True

    class_id = classes[json_class_name]

    image_path = find_image_path(
        image_dir=image_dir,
        filename_from_json=filename,
        json_path=json_path
    )

    image = Image.open(image_path).convert("RGB")

    actual_width, actual_height = image.size

    crop_box = calculate_crop_box(
        bbox=bbox,
        image_width=actual_width,
        image_height=actual_height,
        crop_size=crop_size
    )

    cropped_image = image.crop(crop_box)

    new_bbox = recalculate_bbox_after_crop(
        bbox=bbox,
        crop_box=crop_box
    )

    yolo_line = bbox_to_yolo_format(
        class_id=class_id,
        bbox=new_bbox,
        image_size=crop_size
    )

    output_image_path.parent.mkdir(parents=True, exist_ok=True)

    # YOLO 학습용으로 jpg 저장
    cropped_image.save(output_image_path, quality=95)

    if save_yolo:
        output_label_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_label_path, "w", encoding="utf-8") as f:
            f.write(yolo_line + "\n")

    return {
        "json_path": str(json_path),
        "image_path": str(image_path),
        "output_image_path": str(output_image_path),
        "output_label_path": str(output_label_path),
        "filename": filename,
        "raw_label": raw_label,
        "json_class_name": json_class_name,
        "folder_class_name": folder_class_name,
        "class_id": class_id,
        "class_mismatch": class_mismatch,
        "original_bbox": bbox,
        "crop_box": crop_box,
        "new_bbox": new_bbox,
        "yolo_line": yolo_line
    }


# ============================================================
# 10. data.yaml 생성
# ============================================================

def write_data_yaml(output_root, config_path):
    """
    YOLOv8 학습용 data.yaml 파일을 생성합니다.
    """
    output_root = Path(output_root)
    config_path = Path(config_path)

    classes, _, _ = load_class_config(config_path)

    sorted_classes = sorted(classes.items(), key=lambda item: item[1])

    yaml_path = output_root / "data.yaml"

    lines = []
    lines.append(f"path: {output_root.as_posix()}")
    lines.append("train: images/train")
    lines.append("val: images/val")
    lines.append("test: images/test")
    lines.append("")
    lines.append("names:")

    for class_name, class_id in sorted_classes:
        lines.append(f"  {class_id}: {class_name}")

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return yaml_path

# ============================================================
# 10-1. COCO JSON 생성
# ============================================================

def build_coco_categories(config_path):
    """
    COCO categories 목록을 생성합니다.

    COCO 형식:
    [
      {"id": 0, "name": "manhole", "supercategory": "road_hazard"},
      ...
    ]
    """
    classes, _, _ = load_class_config(config_path)

    sorted_classes = sorted(classes.items(), key=lambda item: item[1])

    categories = []

    for class_name, class_id in sorted_classes:
        categories.append({
            "id": class_id,
            "name": class_name,
            "supercategory": "road_hazard"
        })

    return categories


def save_coco_json(output_root, split, coco_images, coco_annotations, config_path):
    """
    split별 COCO JSON 파일을 저장합니다.

    저장 위치:
    output_root/coco/annotations/instances_test.json
    """
    output_root = Path(output_root)

    coco_dir = output_root / "coco" / "annotations"
    coco_dir.mkdir(parents=True, exist_ok=True)

    coco_data = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": build_coco_categories(config_path)
    }

    coco_path = coco_dir / f"instances_{split}.json"

    with open(coco_path, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)

    return coco_path





# ============================================================
# 11. 리포트 작성
# ============================================================

def write_preprocess_report(output_root, summary, errors, warnings):
    """
    전처리 결과 리포트를 txt 파일로 저장합니다.
    """
    output_root = Path(output_root)
    report_path = output_root / "preprocess_report.txt"

    output_root.mkdir(parents=True, exist_ok=True)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("========================================")
    lines.append("AI Hub 자전거도로 이상 데이터 전처리 리포트")
    lines.append("========================================")
    lines.append(f"생성 시간: {now}")
    lines.append("")
    lines.append("[처리 요약]")
    lines.append(f"입력 폴더: {summary.get('input_root')}")
    lines.append(f"출력 폴더: {summary.get('output_root')}")
    lines.append(f"crop 크기: {summary.get('crop_size')}")
    lines.append(f"YOLO txt 생성: {summary.get('save_yolo')}")
    lines.append(f"COCO json 생성: {summary.get('save_coco')}")
    

    coco_paths = summary.get("coco_paths", {})
    if coco_paths:
        lines.append("[COCO JSON 경로]")
        for split_name, coco_path in coco_paths.items():
            lines.append(f"{split_name}: {coco_path}")
        lines.append("")
        
    lines.append(f"전체 JSON 수: {summary.get('total_json')}")
    lines.append(f"성공 처리 수: {summary.get('success_count')}")
    lines.append(f"실패 처리 수: {summary.get('fail_count')}")
    lines.append(f"경고 수: {len(warnings)}")
    lines.append("")
    lines.append("[split별 처리 수]")
    split_counts = summary.get("split_counts", {})
    for split_name, count in split_counts.items():
        lines.append(f"{split_name}: {count}")
    lines.append("")
    lines.append("[클래스별 처리 수]")
    class_counts = summary.get("class_counts", {})
    for class_name, count in class_counts.items():
        lines.append(f"{class_name}: {count}")
    lines.append("")
    lines.append("[경고 목록]")
    if warnings:
        for idx, warning in enumerate(warnings, start=1):
            lines.append(f"{idx}. {warning}")
    else:
        lines.append("경고 없음")
    lines.append("")
    lines.append("[오류 목록]")
    if errors:
        for idx, error in enumerate(errors, start=1):
            lines.append(f"{idx}. {error}")
    else:
        lines.append("오류 없음")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_path


# ============================================================
# 12. 기존 04_split 구조 전체 또는 일부 처리
# ============================================================

def process_split_dataset(
    input_root,
    output_root,
    config_path,
    crop_size=640,
    splits=("train", "val", "test"),
    preview_every=1000,
    max_per_class=None,
    save_yolo=True,
    save_coco=True,
    progress_callback=None
):
    """
    기존 04_split 구조를 유지하면서 데이터셋을 처리합니다.

    max_per_class:
    - None: 전체 처리
    - 30: 클래스당 30장만 처리
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    config_path = Path(config_path)

    classes, folder_alias, label_alias = load_class_config(config_path)

    if not input_root.exists():
        raise FileNotFoundError(f"입력 폴더를 찾을 수 없습니다: {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)

    total_json = 0
    success_count = 0
    fail_count = 0

    errors = []
    warnings = []

    split_counts = {split: 0 for split in splits}
    class_counts = {class_name: 0 for class_name in classes.keys()}

    processed_count = 0

        # COCO 저장용 데이터
    coco_images_by_split = {split: [] for split in splits}
    coco_annotations_by_split = {split: [] for split in splits}

    coco_image_id = 1
    coco_annotation_id = 1

    for split in splits:
        split_dir = input_root / split

        if not split_dir.exists():
            warnings.append(f"split 폴더 없음: {split_dir}")
            continue

        for class_folder_name, folder_class_name in folder_alias.items():
            class_dir = split_dir / class_folder_name

            if not class_dir.exists():
                warnings.append(f"클래스 폴더 없음: {class_dir}")
                continue

            image_dir = class_dir / "images"
            json_dir = class_dir / "annotations_json"

            if not image_dir.exists():
                warnings.append(f"images 폴더 없음: {image_dir}")
                continue

            if not json_dir.exists():
                warnings.append(f"annotations_json 폴더 없음: {json_dir}")
                continue

            json_files = sorted(json_dir.glob("*.json"))

            if max_per_class is not None:
                json_files = json_files[:max_per_class]

            total_json += len(json_files)

            for json_path in json_files:
                try:
                    stem = json_path.stem

                    output_image_path = output_root / "images" / split / f"{stem}_crop{crop_size}.jpg"
                    output_label_path = output_root / "labels" / split / f"{stem}_crop{crop_size}.txt"

                    result = process_one_json(
                        json_path=json_path,
                        image_dir=image_dir,
                        output_image_path=output_image_path,
                        output_label_path=output_label_path,
                        config_path=config_path,
                        folder_class_name=folder_class_name,
                        crop_size=crop_size,
                        save_yolo=save_yolo
                    )

                    success_count += 1
                    processed_count += 1

                    split_counts[split] += 1
                    class_counts[result["json_class_name"]] += 1

                    if progress_callback is not None and total_json > 0:
                        progress_callback(processed_count, total_json)


                    if result["class_mismatch"]:
                        warnings.append(
                            f"클래스 불일치: {json_path} | "
                            f"폴더={result['folder_class_name']}, JSON={result['json_class_name']}"
                        )

                                        # COCO images 항목 추가
                    coco_images_by_split[split].append({
                        "id": coco_image_id,
                        "file_name": output_image_path.name,
                        "width": crop_size,
                        "height": crop_size
                    })

                    # COCO annotations 항목 추가
                    coco_bbox = result["new_bbox"]
                    coco_area = float(coco_bbox[2] * coco_bbox[3])

                    coco_annotations_by_split[split].append({
                        "id": coco_annotation_id,
                        "image_id": coco_image_id,
                        "category_id": result["class_id"],
                        "bbox": [
                            float(coco_bbox[0]),
                            float(coco_bbox[1]),
                            float(coco_bbox[2]),
                            float(coco_bbox[3])
                        ],
                        "area": coco_area,
                        "iscrowd": 0
                    })

                    coco_image_id += 1
                    coco_annotation_id += 1


                    if processed_count % preview_every == 0:
                        print(f"[INFO] {processed_count}개 처리 완료")

                except Exception as e:
                    fail_count += 1
                    processed_count += 1
                    errors.append(f"{json_path} | {str(e)}")

                    if progress_callback is not None and total_json > 0:
                        progress_callback(processed_count, total_json)

    yaml_path = None

    if save_yolo:
        yaml_path = write_data_yaml(output_root, config_path)

        # COCO JSON 저장


    coco_paths = {}

    if save_coco:
        for split in splits:
            coco_path = save_coco_json(
                output_root=output_root,
                split=split,
                coco_images=coco_images_by_split[split],
                coco_annotations=coco_annotations_by_split[split],
                config_path=config_path
            )
            coco_paths[split] = str(coco_path)





    summary = {
    "input_root": str(input_root),
    "output_root": str(output_root),
    "crop_size": crop_size,
    "total_json": total_json,
    "success_count": success_count,
    "fail_count": fail_count,
    "split_counts": split_counts,
    "class_counts": class_counts,
    "data_yaml": str(yaml_path) if yaml_path is not None else None,
    "coco_paths": coco_paths,
    "save_yolo": save_yolo,
    "save_coco": save_coco
    }

    report_path = write_preprocess_report(
        output_root=output_root,
        summary=summary,
        errors=errors,
        warnings=warnings
    )

    return {
    "summary": summary,
    "errors": errors,
    "warnings": warnings,
    "report_path": str(report_path),
    "data_yaml": str(yaml_path) if yaml_path is not None else None,
    "coco_paths": coco_paths
    }


# ============================================================
# 13. 미분할 원본 데이터 7:2:1 자동 분할
# ============================================================

def split_json_files_by_ratio(json_files, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """
    JSON 파일 목록을 7:2:1 비율로 나눕니다.

    원본 파일은 이동/복사하지 않고, 목록만 나눕니다.
    """
    json_files = list(json_files)

    rng = random.Random(seed)
    rng.shuffle(json_files)

    total = len(json_files)

    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_files = json_files[:train_count]
    val_files = json_files[train_count:train_count + val_count]
    test_files = json_files[train_count + val_count:]

    return {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }


def process_raw_dataset_with_auto_split(
    input_root,
    output_root,
    config_path,
    crop_size=640,
    preview_every=1000,
    max_per_class=None,
    seed=42,
    save_yolo=True,
    save_coco=True,
    progress_callback=None
):
    """
    split이 안 된 클래스별 원본 데이터셋을 7:2:1로 자동 분할하여 처리합니다.

    입력 구조:
    raw_dataset/
    ├── 00_manhole/
    │   ├── images/
    │   └── annotations_json/
    ├── 01_pothole/
    └── ...

    출력 구조:
    output_root/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── coco/
    │   └── annotations/
    │       ├── instances_train.json
    │       ├── instances_val.json
    │       └── instances_test.json
    ├── data.yaml
    └── preprocess_report.txt

    중요:
    - 원본 raw_dataset은 읽기만 합니다.
    - 실제 train/val/test 폴더를 원본 안에 만들지 않습니다.
    - 프로그램 내부에서 JSON 목록만 나누고, 출력 폴더에만 결과를 생성합니다.
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    config_path = Path(config_path)

    classes, folder_alias, label_alias = load_class_config(config_path)

    if not input_root.exists():
        raise FileNotFoundError(f"입력 폴더를 찾을 수 없습니다: {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)

    splits = ("train", "val", "test")

    total_json = 0
    success_count = 0
    fail_count = 0

    errors = []
    warnings = []

    split_counts = {split: 0 for split in splits}
    class_counts = {class_name: 0 for class_name in classes.keys()}

    processed_count = 0

    # COCO 저장용 데이터
    coco_images_by_split = {split: [] for split in splits}
    coco_annotations_by_split = {split: [] for split in splits}

    coco_image_id = 1
    coco_annotation_id = 1

    for class_folder_name, folder_class_name in folder_alias.items():
        class_dir = input_root / class_folder_name

        if not class_dir.exists():
            warnings.append(f"클래스 폴더 없음: {class_dir}")
            continue

        image_dir = class_dir / "images"
        json_dir = class_dir / "annotations_json"

        if not image_dir.exists():
            warnings.append(f"images 폴더 없음: {image_dir}")
            continue

        if not json_dir.exists():
            warnings.append(f"annotations_json 폴더 없음: {json_dir}")
            continue

        json_files = sorted(json_dir.glob("*.json"))

        # 테스트 모드일 때는 클래스당 max_per_class개만 사용
        # 예: 30이면 클래스별 30장을 랜덤으로 골라 7:2:1로 나눔
        rng = random.Random(seed)
        rng.shuffle(json_files)

        if max_per_class is not None:
            json_files = json_files[:max_per_class]

        total_json += len(json_files)

        split_json_map = split_json_files_by_ratio(
            json_files=json_files,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            seed=seed
        )

        for split in splits:
            for json_path in split_json_map[split]:
                try:
                    stem = json_path.stem

                    output_image_path = output_root / "images" / split / f"{stem}_crop{crop_size}.jpg"
                    output_label_path = output_root / "labels" / split / f"{stem}_crop{crop_size}.txt"

                    result = process_one_json(
                        json_path=json_path,
                        image_dir=image_dir,
                        output_image_path=output_image_path,
                        output_label_path=output_label_path,
                        config_path=config_path,
                        folder_class_name=folder_class_name,
                        crop_size=crop_size,
                        save_yolo=save_yolo
                    )

                    success_count += 1
                    processed_count += 1

                    split_counts[split] += 1
                    class_counts[result["json_class_name"]] += 1

                    if progress_callback is not None and total_json > 0:
                        progress_callback(processed_count, total_json)

                    if result["class_mismatch"]:
                        warnings.append(
                            f"클래스 불일치: {json_path} | "
                            f"폴더={result['folder_class_name']}, JSON={result['json_class_name']}"
                        )

                    # COCO images 항목 추가
                    coco_images_by_split[split].append({
                        "id": coco_image_id,
                        "file_name": output_image_path.name,
                        "width": crop_size,
                        "height": crop_size
                    })

                    # COCO annotations 항목 추가
                    coco_bbox = result["new_bbox"]
                    coco_area = float(coco_bbox[2] * coco_bbox[3])

                    coco_annotations_by_split[split].append({
                        "id": coco_annotation_id,
                        "image_id": coco_image_id,
                        "category_id": result["class_id"],
                        "bbox": [
                            float(coco_bbox[0]),
                            float(coco_bbox[1]),
                            float(coco_bbox[2]),
                            float(coco_bbox[3])
                        ],
                        "area": coco_area,
                        "iscrowd": 0
                    })

                    coco_image_id += 1
                    coco_annotation_id += 1

                    if processed_count % preview_every == 0:
                        print(f"[INFO] {processed_count}개 처리 완료")

                except Exception as e:
                    fail_count += 1
                    processed_count += 1
                    errors.append(f"{json_path} | {str(e)}")

                    if progress_callback is not None and total_json > 0:
                        progress_callback(processed_count, total_json)

    yaml_path = None

    if save_yolo:
        yaml_path = write_data_yaml(output_root, config_path)

    # COCO JSON 저장
    coco_paths = {}

    if save_coco:
        for split in splits:
            coco_path = save_coco_json(
                output_root=output_root,
                split=split,
                coco_images=coco_images_by_split[split],
                coco_annotations=coco_annotations_by_split[split],
                config_path=config_path
            )
            coco_paths[split] = str(coco_path)

    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "crop_size": crop_size,
        "total_json": total_json,
        "success_count": success_count,
        "fail_count": fail_count,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "data_yaml": str(yaml_path) if yaml_path is not None else None,
        "coco_paths": coco_paths,
        "save_yolo": save_yolo,
        "save_coco": save_coco,
        "split_mode": "auto_7_2_1",
        "random_seed": seed
    }

    report_path = write_preprocess_report(
        output_root=output_root,
        summary=summary,
        errors=errors,
        warnings=warnings
    )

    return {
        "summary": summary,
        "errors": errors,
        "warnings": warnings,
        "report_path": str(report_path),
        "data_yaml": str(yaml_path) if yaml_path is not None else None,
        "coco_paths": coco_paths
    }



# ============================================================
# 13. 단독 테스트 실행부
# ============================================================

if __name__ == "__main__":
    """
    테스트 실행 설정

    현재 설정:
    - test split만 처리
    - 클래스당 30장만 처리
    - 출력 폴더: YOLO_GUI_640_TEST_30
    """

    BASE_DIR = Path("D:/Hanium_Bike_AI")

    INPUT_ROOT = BASE_DIR / "04_split"
    OUTPUT_ROOT = BASE_DIR / "05_datasets" / "YOLO_GUI_640_TEST_30"
    CONFIG_PATH = BASE_DIR / "03_scripts" / "gui_preprocessor" / "class_map.json"

    result = process_split_dataset(
        input_root=INPUT_ROOT,
        output_root=OUTPUT_ROOT,
        config_path=CONFIG_PATH,
        crop_size=640,
        splits=("test",),
        preview_every=10,
        max_per_class=30
    )

    print("========================================")
    print("전처리 완료")
    print("========================================")
    print(f"출력 폴더: {OUTPUT_ROOT}")
    print(f"data.yaml: {result['data_yaml']}")
    print(f"리포트: {result['report_path']}")
    print(f"오류 수: {len(result['errors'])}")
    print(f"경고 수: {len(result['warnings'])}")