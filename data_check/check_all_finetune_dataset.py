from pathlib import Path
import cv2
import csv
import shutil

# ============================================================
# 설정
# ============================================================

BASE_DIR = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\last_yolo_0704"
)

TARGET_FOLDERS = [
    "new_bollard",
    "new_manhole",
    "new_pothole",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TARGET_SIZE = 640

# padding 색상: YOLO letterbox에서 흔히 쓰는 회색 계열
PAD_COLOR = (114, 114, 114)

# 결과 폴더가 이미 있으면 중단
STOP_IF_OUTPUT_EXISTS = True

# 이미지 저장 품질
JPEG_QUALITY = 95
PNG_COMPRESSION = 3


# ============================================================
# 기본 함수
# ============================================================

def get_image_files(images_dir: Path):
    if not images_dir.exists():
        return []

    return sorted([
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])


def get_label_files(labels_dir: Path):
    if not labels_dir.exists():
        return []

    return sorted([
        p for p in labels_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    ])


def check_image_label_pair(images_dir: Path, labels_dir: Path):
    image_files = get_image_files(images_dir)
    label_files = get_label_files(labels_dir)

    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    matched = image_stems & label_stems
    images_without_label = sorted(image_stems - label_stems)
    labels_without_image = sorted(label_stems - image_stems)

    return {
        "image_files": image_files,
        "label_files": label_files,
        "matched_count": len(matched),
        "images_without_label": images_without_label,
        "labels_without_image": labels_without_image,
    }


# ============================================================
# YOLO 라벨 읽기 / 쓰기
# ============================================================

def read_yolo_label(label_path: Path):
    """
    YOLO bbox txt 읽기
    형식:
    class_id x_center y_center width height
    """
    boxes = []
    invalid_lines = []

    if not label_path.exists():
        return boxes, invalid_lines

    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = label_path.read_text(encoding="cp949").strip()

    if text == "":
        return boxes, invalid_lines

    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()

        if len(parts) != 5:
            invalid_lines.append((line_no, line))
            continue

        try:
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            box_w = float(parts[3])
            box_h = float(parts[4])
        except ValueError:
            invalid_lines.append((line_no, line))
            continue

        boxes.append({
            "class_id": class_id,
            "x_center": x_center,
            "y_center": y_center,
            "box_w": box_w,
            "box_h": box_h,
        })

    return boxes, invalid_lines


def write_yolo_label(label_path: Path, boxes):
    """
    보정된 YOLO bbox txt 저장
    """
    lines = []

    for box in boxes:
        line = (
            f"{box['class_id']} "
            f"{box['x_center']:.6f} "
            f"{box['y_center']:.6f} "
            f"{box['box_w']:.6f} "
            f"{box['box_h']:.6f}"
        )
        lines.append(line)

    label_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# letterbox 이미지 변환
# ============================================================

def letterbox_image(image, target_size=640, pad_color=(114, 114, 114)):
    """
    원본 비율 유지 + padding 추가하여 target_size x target_size 생성

    반환:
    - letterboxed image
    - scale
    - pad_x
    - pad_y
    - resized_w
    - resized_h
    """
    original_h, original_w = image.shape[:2]

    scale = min(target_size / original_w, target_size / original_h)

    resized_w = int(round(original_w * scale))
    resized_h = int(round(original_h * scale))

    resized = cv2.resize(
        image,
        (resized_w, resized_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    canvas = cv2.copyMakeBorder(
        resized,
        top=0,
        bottom=0,
        left=0,
        right=0,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_color
    )

    # 640x640 회색 배경 생성
    canvas = cv2.UMat(
        cv2.resize(
            cv2.imread(str(Path(__file__))) if False else resized,
            (resized_w, resized_h)
        )
    )

    # 위의 UMat 우회 대신 명확한 numpy 캔버스 생성
    import numpy as np
    output = np.full(
        (target_size, target_size, 3),
        pad_color,
        dtype=image.dtype
    )

    pad_x = (target_size - resized_w) // 2
    pad_y = (target_size - resized_h) // 2

    output[
        pad_y:pad_y + resized_h,
        pad_x:pad_x + resized_w
    ] = resized

    return output, scale, pad_x, pad_y, resized_w, resized_h


# ============================================================
# YOLO bbox 좌표 보정
# ============================================================

def adjust_yolo_boxes_for_letterbox(boxes, original_w, original_h, scale, pad_x, pad_y, target_size=640):
    """
    기존 YOLO 정규화 좌표를 letterbox 이후의 640x640 기준 좌표로 보정
    """
    adjusted_boxes = []

    for box in boxes:
        class_id = box["class_id"]

        # 기존 YOLO 정규화 좌표 -> 원본 픽셀 좌표
        old_x_center = box["x_center"] * original_w
        old_y_center = box["y_center"] * original_h
        old_box_w = box["box_w"] * original_w
        old_box_h = box["box_h"] * original_h

        # 원본 픽셀 좌표 -> resized + padding 적용 좌표
        new_x_center = old_x_center * scale + pad_x
        new_y_center = old_y_center * scale + pad_y
        new_box_w = old_box_w * scale
        new_box_h = old_box_h * scale

        # 640 기준 YOLO 정규화 좌표로 변환
        new_x_center_norm = new_x_center / target_size
        new_y_center_norm = new_y_center / target_size
        new_box_w_norm = new_box_w / target_size
        new_box_h_norm = new_box_h / target_size

        # 경계 보정
        new_x_center_norm = max(0.0, min(1.0, new_x_center_norm))
        new_y_center_norm = max(0.0, min(1.0, new_y_center_norm))
        new_box_w_norm = max(0.0, min(1.0, new_box_w_norm))
        new_box_h_norm = max(0.0, min(1.0, new_box_h_norm))

        adjusted_boxes.append({
            "class_id": class_id,
            "x_center": new_x_center_norm,
            "y_center": new_y_center_norm,
            "box_w": new_box_w_norm,
            "box_h": new_box_h_norm,
        })

    return adjusted_boxes


def save_image(output_path: Path, image):
    suffix = output_path.suffix.lower()

    if suffix in [".jpg", ".jpeg"]:
        cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    elif suffix == ".png":
        cv2.imwrite(str(output_path), image, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
    else:
        cv2.imwrite(str(output_path), image)


# ============================================================
# 폴더 하나 처리
# ============================================================

def process_one_folder(folder_name: str):
    input_root = BASE_DIR / folder_name
    input_images_dir = input_root / "images"
    input_labels_dir = input_root / "labels"

    output_root = BASE_DIR / f"{folder_name}_640"
    output_images_dir = output_root / "images"
    output_labels_dir = output_root / "labels"
    report_csv = output_root / "resize_letterbox_report.csv"

    print()
    print("=" * 100)
    print(f"[처리 시작] {folder_name}")
    print("=" * 100)
    print(f"입력 폴더: {input_root}")
    print(f"출력 폴더: {output_root}")

    if not input_images_dir.exists():
        raise FileNotFoundError(f"images 폴더가 없습니다: {input_images_dir}")

    if not input_labels_dir.exists():
        raise FileNotFoundError(f"labels 폴더가 없습니다: {input_labels_dir}")

    if output_root.exists() and STOP_IF_OUTPUT_EXISTS:
        raise FileExistsError(
            f"\n[중단] 결과 폴더가 이미 존재합니다.\n"
            f"기존 결과 보호를 위해 중단합니다.\n"
            f"폴더를 삭제하거나 이름을 변경한 뒤 다시 실행하세요.\n"
            f"경로: {output_root}"
        )

    pair_result = check_image_label_pair(input_images_dir, input_labels_dir)

    image_files = pair_result["image_files"]
    images_without_label = pair_result["images_without_label"]
    labels_without_image = pair_result["labels_without_image"]

    print("-" * 100)
    print("[1단계] 이미지-라벨 매칭 확인")
    print(f"이미지 개수: {len(image_files)}")
    print(f"라벨 txt 개수: {len(pair_result['label_files'])}")
    print(f"매칭 개수: {pair_result['matched_count']}")
    print(f"라벨 없는 이미지 개수: {len(images_without_label)}")
    print(f"이미지 없는 라벨 개수: {len(labels_without_image)}")

    if images_without_label:
        print("\n[라벨 없는 이미지 예시]")
        for item in images_without_label[:20]:
            print(item)

    if labels_without_image:
        print("\n[이미지 없는 라벨 예시]")
        for item in labels_without_image[:20]:
            print(item + ".txt")

    if images_without_label or labels_without_image:
        raise RuntimeError(f"{folder_name}의 이미지와 라벨이 1:1로 맞지 않습니다.")

    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    report_rows = []

    print("-" * 100)
    print("[2단계] 640 letterbox 변환 + YOLO 라벨 보정")

    for idx, image_path in enumerate(image_files, start=1):
        label_path = input_labels_dir / f"{image_path.stem}.txt"

        image = cv2.imread(str(image_path))

        if image is None:
            report_rows.append({
                "file_name": image_path.name,
                "label_name": label_path.name,
                "status": "IMAGE_READ_ERROR",
                "original_width": "",
                "original_height": "",
                "new_width": "",
                "new_height": "",
                "scale": "",
                "pad_x": "",
                "pad_y": "",
                "bbox_count": "",
                "invalid_line_count": "",
            })
            continue

        original_h, original_w = image.shape[:2]

        boxes, invalid_lines = read_yolo_label(label_path)

        letterboxed, scale, pad_x, pad_y, resized_w, resized_h = letterbox_image(
            image,
            target_size=TARGET_SIZE,
            pad_color=PAD_COLOR
        )

        adjusted_boxes = adjust_yolo_boxes_for_letterbox(
            boxes=boxes,
            original_w=original_w,
            original_h=original_h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            target_size=TARGET_SIZE
        )

        output_image_path = output_images_dir / image_path.name
        output_label_path = output_labels_dir / label_path.name

        save_image(output_image_path, letterboxed)
        write_yolo_label(output_label_path, adjusted_boxes)

        if invalid_lines:
            status = "DONE_WITH_INVALID_LABEL_LINES_SKIPPED"
        else:
            status = "DONE"

        report_rows.append({
            "file_name": image_path.name,
            "label_name": label_path.name,
            "status": status,
            "original_width": original_w,
            "original_height": original_h,
            "new_width": TARGET_SIZE,
            "new_height": TARGET_SIZE,
            "scale": scale,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "resized_width_without_padding": resized_w,
            "resized_height_without_padding": resized_h,
            "bbox_count": len(boxes),
            "invalid_line_count": len(invalid_lines),
        })

        if idx % 50 == 0:
            print(f"진행 중: {idx}/{len(image_files)}")

    with open(report_csv, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "file_name",
            "label_name",
            "status",
            "original_width",
            "original_height",
            "new_width",
            "new_height",
            "scale",
            "pad_x",
            "pad_y",
            "resized_width_without_padding",
            "resized_height_without_padding",
            "bbox_count",
            "invalid_line_count",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    verify_output(output_images_dir, output_labels_dir, folder_name)

    print(f"[완료] {folder_name}")
    print(f"리포트 저장: {report_csv}")


# ============================================================
# 최종 검증
# ============================================================

def verify_output(output_images_dir: Path, output_labels_dir: Path, folder_name: str):
    output_images = get_image_files(output_images_dir)
    output_labels = get_label_files(output_labels_dir)

    image_stems = {p.stem for p in output_images}
    label_stems = {p.stem for p in output_labels}

    matched = image_stems & label_stems
    images_without_label = image_stems - label_stems
    labels_without_image = label_stems - image_stems

    wrong_size = []

    for img_path in output_images:
        img = cv2.imread(str(img_path))
        if img is None:
            wrong_size.append((img_path.name, "READ_ERROR"))
            continue

        h, w = img.shape[:2]
        if w != TARGET_SIZE or h != TARGET_SIZE:
            wrong_size.append((img_path.name, f"{w}x{h}"))

    print("-" * 100)
    print(f"[3단계] 결과 검증: {folder_name}")
    print(f"결과 이미지 개수: {len(output_images)}")
    print(f"결과 라벨 개수: {len(output_labels)}")
    print(f"결과 매칭 개수: {len(matched)}")
    print(f"라벨 없는 이미지 개수: {len(images_without_label)}")
    print(f"이미지 없는 라벨 개수: {len(labels_without_image)}")
    print(f"640x640이 아닌 이미지 개수: {len(wrong_size)}")

    if wrong_size:
        print("\n[640x640이 아닌 이미지 예시]")
        for item in wrong_size[:20]:
            print(item)

    if (
        len(output_images) == len(output_labels)
        and len(output_images) == len(matched)
        and len(wrong_size) == 0
    ):
        print("[OK] 결과 images/labels가 정상이며 모든 이미지가 640x640입니다.")
    else:
        print("[주의] 결과 데이터에 문제가 있을 수 있습니다.")


# ============================================================
# 메인 실행
# ============================================================

def main():
    print("=" * 100)
    print("new_bollard / new_manhole / new_pothole 640 변환 시작")
    print("방식: 원본 비율 유지 letterbox + YOLO 라벨 좌표 보정")
    print("원본 폴더는 수정하지 않습니다.")
    print("=" * 100)

    for folder_name in TARGET_FOLDERS:
        process_one_folder(folder_name)

    print()
    print("=" * 100)
    print("전체 작업 완료")
    print("=" * 100)

    for folder_name in TARGET_FOLDERS:
        print(BASE_DIR / f"{folder_name}_640")


if __name__ == "__main__":
    main()