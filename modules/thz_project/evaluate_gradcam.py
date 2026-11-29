
from pathlib import Path
import cv2
import numpy as np

BASE = Path(r"D:\THZ_Project\THZ_Project")

# Existing Grad-CAM heatmap
HEATMAP_PATH = BASE / "runs" / "detect" / "gradcam" / "CP_gradcam_heatmap.jpg"

# Original test image
IMAGE_NAME = "D_P_F3_KC_V_LL_CP_V_RL_back_0910151943.jpg"

IMAGE_PATH = BASE / "THZ_SPLIT" / "images" / "test" / IMAGE_NAME
LABEL_PATH = BASE / "THZ_SPLIT" / "labels" / "test" / (Path(IMAGE_NAME).stem + ".txt")

# CP class ID
CP_CLASS_ID = 2

heatmap = cv2.imread(str(HEATMAP_PATH), cv2.IMREAD_GRAYSCALE)
image = cv2.imread(str(IMAGE_PATH))

if heatmap is None or image is None:
    raise FileNotFoundError("Could not load heatmap or original image.")

height, width = image.shape[:2]
heatmap = cv2.resize(heatmap, (width, height))

if not LABEL_PATH.exists():
    raise FileNotFoundError(f"Label not found: {LABEL_PATH}")

inside_values = []
outside_values = []

with open(LABEL_PATH, "r") as file:
    for line in file:
        values = line.strip().split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        if class_id != CP_CLASS_ID:
            continue

        x_center, y_center, box_width, box_height = map(float, values[1:])

        x1 = max(0, int((x_center - box_width / 2) * width))
        y1 = max(0, int((y_center - box_height / 2) * height))
        x2 = min(width, int((x_center + box_width / 2) * width))
        y2 = min(height, int((y_center + box_height / 2) * height))

        mask = np.zeros((height, width), dtype=bool)
        mask[y1:y2, x1:x2] = True

        inside_values.extend(heatmap[mask].astype(float))
        outside_values.extend(heatmap[~mask].astype(float))

if not inside_values:
    raise ValueError("No CP ground-truth bounding box found in this image.")

inside_energy = np.sum(inside_values)
outside_energy = np.sum(outside_values)
total_energy = inside_energy + outside_energy

inside_percentage = 100 * inside_energy / total_energy

print("\nGRAD-CAM QUANTITATIVE EVALUATION")
print("--------------------------------")
print(f"Image: {IMAGE_NAME}")
print(f"CP activation inside ground-truth box: {inside_percentage:.2f}%")
print(f"CP activation outside ground-truth box: {100 - inside_percentage:.2f}%")
print("\nAVERAGE ACTIVATION ANALYSIS")
print("--------------------------------")

inside_mean = np.mean(inside_values)
outside_mean = np.mean(outside_values)

print(f"Mean activation inside CP box: {inside_mean:.4f}")
print(f"Mean activation outside CP box: {outside_mean:.4f}")

if outside_mean > 0:
    ratio = inside_mean / outside_mean
    print(f"Inside/Outside activation ratio: {ratio:.4f}")

print("\nEvaluation completed.")
