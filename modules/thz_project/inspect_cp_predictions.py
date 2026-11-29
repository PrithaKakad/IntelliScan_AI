
from pathlib import Path
from ultralytics import YOLO
import numpy as np

BASE = Path(r"D:\THZ_Project\THZ_Project")

MODEL_PATH = BASE / "runs" / "detect" / "thz_yolo11n-2" / "weights" / "best.pt"
IMAGE_DIR = BASE / "THZ_SPLIT" / "images" / "test"
LABEL_DIR = BASE / "THZ_SPLIT" / "labels" / "test"

CLASS_ID = 2

model = YOLO(str(MODEL_PATH))

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area1 = max(0, box1[2]-box1[0]) * max(0, box1[3]-box1[1])
    area2 = max(0, box2[2]-box2[0]) * max(0, box2[3]-box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


label_files = sorted(LABEL_DIR.glob("*.txt"))

cp_files = []

for label_path in label_files:
    lines = [
        line.strip()
        for line in label_path.read_text().splitlines()
        if line.strip()
    ]

    if any(int(line.split()[0]) == CLASS_ID for line in lines):
        cp_files.append(label_path)

print("CP images found:", len(cp_files))

for index, label_path in enumerate(cp_files, 1):

    image_path = IMAGE_DIR / (label_path.stem + ".jpg")

    results = model.predict(
        source=str(image_path),
        imgsz=416,
        conf=0.001,
        iou=0.7,
        rect=False,
        verbose=False
    )

    image = results[0].orig_img
    height, width = image.shape[:2]

    gt_boxes = []

    for line in label_path.read_text().splitlines():
        values = line.strip().split()

        if len(values) != 5 or int(values[0]) != CLASS_ID:
            continue

        xc, yc, bw, bh = map(float, values[1:])

        gt_boxes.append([
            (xc-bw/2)*width,
            (yc-bh/2)*height,
            (xc+bw/2)*width,
            (yc+bh/2)*height
        ])

    predictions = []

    for box in results[0].boxes:
        if int(box.cls.item()) == CLASS_ID:
            predictions.append((
                float(box.conf.item()),
                box.xyxy[0].cpu().numpy().tolist()
            ))

    print(f"\n[{index}/8] {image_path.name}")
    print("Ground-truth CP boxes:", len(gt_boxes))
    print("Predicted CP boxes:", len(predictions))

    for gt_index, gt_box in enumerate(gt_boxes, 1):

        best_iou = 0
        best_conf = 0

        for confidence, pred_box in predictions:
            iou = calculate_iou(gt_box, pred_box)

            if iou > best_iou:
                best_iou = iou
                best_conf = confidence

        print(
            f"GT box {gt_index}: "
            f"Best IoU={best_iou:.4f}, "
            f"Prediction confidence={best_conf:.4f}"
        )

print("\nPrediction inspection completed.")
