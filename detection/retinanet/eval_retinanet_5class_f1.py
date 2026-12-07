from pathlib import Path
import csv
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from torchvision.transforms import functional as F
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models import ResNet50_Weights


# ============================================================
# RetinaNet 5CLASS F1-score 평가 코드
# ------------------------------------------------------------
# 평가 대상:
# D:\Hanium_Bike_AI\07_results\retinanet_train\retinanet_resnet50_fpn_5class_e30\weights\best.pth
#
# 평가 데이터:
# D:\Hanium_Bike_AI\05_datasets\YOLO_640_5class_final\test
#
# 기준:
# confidence threshold = 0.25
# IoU threshold = 0.50
# ============================================================

BASE_DIR = Path(r"D:\Hanium_Bike_AI")

DATASET_DIR = BASE_DIR / "05_datasets" / "YOLO_640_5class_final"

MODEL_PATH = (
    BASE_DIR
    / "07_results"
    / "retinanet_train"
    / "retinanet_resnet50_fpn_5class_e30"
    / "weights"
    / "best.pth"
)

OUTPUT_DIR = (
    BASE_DIR
    / "07_results"
    / "retinanet_train"
    / "retinanet_resnet50_fpn_5class_e30"
    / "f1_eval"
)

CLASS_NAMES = [
    "manhole",
    "pothole",
    "flood_area",
    "bollard",
    "crack",
]

NUM_CLASSES = len(CLASS_NAMES) + 1  # background 포함, 총 6

SPLIT = "test"

CONF_THRESH = 0.25
IOU_THRESH = 0.50

BATCH_SIZE = 1
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def collect_images(image_dir: Path):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(image_dir.glob(f"*{ext}"))
    return sorted(files)


def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h

    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))

    return [x1, y1, x2, y2]


def box_iou(box1, box2):
    """
    box1, box2: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


def collate_fn(batch):
    images, targets, paths = zip(*batch)
    return list(images), list(targets), list(paths)


class YoloTxtEvalDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str):
        self.image_dir = dataset_dir / "images" / split
        self.label_dir = dataset_dir / "labels" / split

        if not self.image_dir.exists():
            raise FileNotFoundError(f"이미지 폴더 없음: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(f"라벨 폴더 없음: {self.label_dir}")

        image_files = collect_images(self.image_dir)

        valid_files = []

        for img_path in image_files:
            label_path = self.label_dir / f"{img_path.stem}.txt"

            if label_path.exists() and label_path.stat().st_size > 0:
                valid_files.append(img_path)

        self.image_files = valid_files

        print(f"[{split}] 평가 이미지 수: {len(self.image_files)}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size

        gt_boxes = []
        gt_labels = []

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(f"라벨 형식 오류: {label_path}, line={line}")

                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:])

                if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                    raise ValueError(f"클래스 번호 오류: {label_path}, class={cls_id}")

                box = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)

                if box[2] <= box[0] or box[3] <= box[1]:
                    continue

                # RetinaNet label 기준으로 +1
                gt_boxes.append(box)
                gt_labels.append(cls_id + 1)

        target = {
            "boxes": torch.tensor(gt_boxes, dtype=torch.float32),
            "labels": torch.tensor(gt_labels, dtype=torch.int64),
        }

        image_tensor = F.to_tensor(image)

        return image_tensor, target, str(img_path)


def build_model():
    model = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=NUM_CLASSES,
        trainable_backbone_layers=5,
    )
    return model


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"모델 파일 없음: {MODEL_PATH}")

    model = build_model()

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    # 우리 학습 코드에서 저장한 key는 "model"
    model.load_state_dict(checkpoint["model"])

    model.to(DEVICE)
    model.eval()

    print("=" * 80)
    print("RetinaNet best.pth 로드 완료")
    print(f"MODEL_PATH: {MODEL_PATH}")
    print(f"checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"checkpoint best_map50: {checkpoint.get('best_map50')}")
    print("=" * 80)

    return model


def update_counts_for_image(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, stats):
    """
    이미지 1장에 대해 TP / FP / FN 계산.

    matching 방식:
    - confidence threshold 이상 prediction만 사용
    - 클래스별로 분리
    - prediction score 높은 순서대로 GT와 매칭
    - IoU >= IOU_THRESH이면 TP
    - 매칭 실패 prediction은 FP
    - 끝까지 매칭 안 된 GT는 FN
    """

    # confidence threshold 적용
    keep = pred_scores >= CONF_THRESH

    pred_boxes = pred_boxes[keep]
    pred_labels = pred_labels[keep]
    pred_scores = pred_scores[keep]

    for label_id in range(1, NUM_CLASSES):
        cls_pred_indices = torch.where(pred_labels == label_id)[0]
        cls_gt_indices = torch.where(gt_labels == label_id)[0]

        cls_pred_boxes = pred_boxes[cls_pred_indices].detach().cpu().tolist()
        cls_pred_scores = pred_scores[cls_pred_indices].detach().cpu().tolist()
        cls_gt_boxes = gt_boxes[cls_gt_indices].detach().cpu().tolist()

        # prediction을 score 높은 순서대로 정렬
        pred_order = sorted(
            range(len(cls_pred_boxes)),
            key=lambda i: cls_pred_scores[i],
            reverse=True,
        )

        matched_gt = set()

        for pred_i in pred_order:
            pred_box = cls_pred_boxes[pred_i]

            best_iou = 0.0
            best_gt_idx = -1

            for gt_i, gt_box in enumerate(cls_gt_boxes):
                if gt_i in matched_gt:
                    continue

                iou = box_iou(pred_box, gt_box)

                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_i

            class_index = label_id - 1

            if best_iou >= IOU_THRESH and best_gt_idx >= 0:
                stats[class_index]["TP"] += 1
                matched_gt.add(best_gt_idx)
            else:
                stats[class_index]["FP"] += 1

        # 매칭되지 않은 GT는 FN
        fn_count = len(cls_gt_boxes) - len(matched_gt)
        class_index = label_id - 1
        stats[class_index]["FN"] += fn_count


def calc_precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


@torch.no_grad()
def evaluate_f1():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()

    dataset = YoloTxtEvalDataset(DATASET_DIR, SPLIT)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE == "cuda"),
    )

    stats = {
        i: {"TP": 0, "FP": 0, "FN": 0}
        for i in range(len(CLASS_NAMES))
    }

    pbar = tqdm(loader, desc=f"F1 Eval [{SPLIT}]", ncols=120)

    for images, targets, paths in pbar:
        images = [img.to(DEVICE) for img in images]

        outputs = model(images)

        for output, target in zip(outputs, targets):
            pred_boxes = output["boxes"].detach().cpu()
            pred_scores = output["scores"].detach().cpu()
            pred_labels = output["labels"].detach().cpu()

            gt_boxes = target["boxes"].detach().cpu()
            gt_labels = target["labels"].detach().cpu()

            update_counts_for_image(
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                pred_scores=pred_scores,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                stats=stats,
            )

    # 클래스별 결과 계산
    class_rows = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for class_index, class_name in enumerate(CLASS_NAMES):
        tp = stats[class_index]["TP"]
        fp = stats[class_index]["FP"]
        fn = stats[class_index]["FN"]

        precision, recall, f1 = calc_precision_recall_f1(tp, fp, fn)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        class_rows.append({
            "class_id": class_index,
            "class_name": class_name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    overall_precision, overall_recall, overall_f1 = calc_precision_recall_f1(
        total_tp,
        total_fp,
        total_fn,
    )

    # CSV 저장
    csv_path = OUTPUT_DIR / f"f1_eval_{SPLIT}_conf{CONF_THRESH}_iou{IOU_THRESH}.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        writer.writerow([
            "type",
            "class_id",
            "class_name",
            "TP",
            "FP",
            "FN",
            "precision",
            "recall",
            "f1",
            "conf_thresh",
            "iou_thresh",
        ])

        writer.writerow([
            "overall",
            "",
            "all",
            total_tp,
            total_fp,
            total_fn,
            f"{overall_precision:.6f}",
            f"{overall_recall:.6f}",
            f"{overall_f1:.6f}",
            CONF_THRESH,
            IOU_THRESH,
        ])

        for row in class_rows:
            writer.writerow([
                "class",
                row["class_id"],
                row["class_name"],
                row["TP"],
                row["FP"],
                row["FN"],
                f"{row['precision']:.6f}",
                f"{row['recall']:.6f}",
                f"{row['f1']:.6f}",
                CONF_THRESH,
                IOU_THRESH,
            ])

    print()
    print("=" * 80)
    print("RetinaNet 5CLASS F1 평가 완료")
    print("=" * 80)
    print(f"평가 데이터: {SPLIT}")
    print(f"모델: {MODEL_PATH}")
    print(f"confidence threshold: {CONF_THRESH}")
    print(f"IoU threshold: {IOU_THRESH}")
    print("-" * 80)
    print("[전체 결과]")
    print(f"TP: {total_tp}")
    print(f"FP: {total_fp}")
    print(f"FN: {total_fn}")
    print(f"Precision: {overall_precision:.6f}")
    print(f"Recall   : {overall_recall:.6f}")
    print(f"F1-score : {overall_f1:.6f}")
    print("-" * 80)
    print("[클래스별 결과]")
    for row in class_rows:
        print(
            f"{row['class_id']} {row['class_name']:<15} "
            f"TP={row['TP']:<6} FP={row['FP']:<6} FN={row['FN']:<6} "
            f"P={row['precision']:.6f} R={row['recall']:.6f} F1={row['f1']:.6f}"
        )
    print("-" * 80)
    print(f"CSV 저장: {csv_path}")
    print("=" * 80)


if __name__ == "__main__":
    evaluate_f1()