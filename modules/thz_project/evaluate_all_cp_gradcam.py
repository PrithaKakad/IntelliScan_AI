
from pathlib import Path
import csv
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE = Path(r"D:\THZ_Project\THZ_Project")

MODEL_PATH = (
    BASE / "runs" / "detect" / "thz_yolo11n-2"
    / "weights" / "best.pt"
)

IMAGE_DIR = BASE / "THZ_SPLIT" / "images" / "test"
LABEL_DIR = BASE / "THZ_SPLIT" / "labels" / "test"

OUTPUT_DIR = BASE / "runs" / "detect" / "gradcam_all_cp"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 416
CLASS_ID = 2  # CP = Cell Phone

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

model = YOLO(str(MODEL_PATH))
net = model.model
net.eval()

device = next(net.parameters()).device

for parameter in net.parameters():
    parameter.requires_grad_(True)

print("Model loaded successfully.")
print("Device:", device)

# YOLO11 feature scale and layer mapping
scale_ranges = [
    (0, 2704, 16, "P3"),
    (2704, 3380, 19, "P4"),
    (3380, 3549, 22, "P5")
]

# --------------------------------------------------
# 3. FIND CP TEST IMAGES
# --------------------------------------------------

cp_images = []

for label_path in sorted(LABEL_DIR.glob("*.txt")):
    lines = [
        line.strip()
        for line in label_path.read_text().splitlines()
        if line.strip()
    ]

    if any(int(line.split()[0]) == CLASS_ID for line in lines):
        image_path = IMAGE_DIR / (label_path.stem + ".jpg")

        if image_path.exists():
            cp_images.append((image_path, label_path))

print("\nCP test images found:", len(cp_images))

if not cp_images:
    raise RuntimeError("No CP test images found.")

# --------------------------------------------------
# 4. FUNCTION TO GENERATE GRAD-CAM
# --------------------------------------------------

def generate_gradcam(image):

    original_h, original_w = image.shape[:2]

    letterbox = LetterBox(
        new_shape=(IMG_SIZE, IMG_SIZE),
        auto=False,
        stride=32
    )

    processed = letterbox(image=image)
    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)

    processed = np.ascontiguousarray(
        processed.transpose(2, 0, 1)
    )

    input_tensor = (
        torch.from_numpy(processed)
        .unsqueeze(0)
        .to(device)
        .float() / 255.0
    )

    input_tensor.requires_grad_(True)

    # Find strongest CP class-score anchor
    with torch.enable_grad():
        initial_output = net(input_tensor)
        scores = initial_output[1]["scores"]
        cp_scores = scores[0, CLASS_ID, :]

        anchor_id = int(torch.argmax(cp_scores).item())
        selected_score = cp_scores[anchor_id]

    selected_layer = None
    selected_scale = None

    for start, end, layer_index, scale_name in scale_ranges:
        if start <= anchor_id < end:
            selected_layer = net.model[layer_index]
            selected_scale = scale_name
            break

    if selected_layer is None:
        raise RuntimeError("Could not identify feature layer.")

    activations = []
    gradients = []

    def forward_hook(module, inputs, output_tensor):
        activations.append(output_tensor)
        output_tensor.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = selected_layer.register_forward_hook(forward_hook)

    try:
        net.zero_grad(set_to_none=True)

        with torch.enable_grad():
            output = net(input_tensor)
            target_score = output[1]["scores"][0, CLASS_ID, anchor_id]
            target_score.backward()

    finally:
        hook.remove()

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM gradients missing.")

    activation = activations[0].detach()
    gradient = gradients[0].detach()

    # Grad-CAM calculation
    weights = gradient.mean(dim=(2, 3), keepdim=True)

    cam = (weights * activation).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(IMG_SIZE, IMG_SIZE),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0].cpu().numpy()

    cam -= cam.min()

    if cam.max() > 0:
        cam /= cam.max()

    heatmap = np.uint8(cam * 255)

    # Remove letterbox padding
    scale = min(
        IMG_SIZE / original_w,
        IMG_SIZE / original_h
    )

    resized_w = int(round(original_w * scale))
    resized_h = int(round(original_h * scale))

    pad_w = IMG_SIZE - resized_w
    pad_h = IMG_SIZE - resized_h

    left = int(round(pad_w / 2 - 0.1))
    top = int(round(pad_h / 2 - 0.1))

    heatmap = heatmap[
        top:top + resized_h,
        left:left + resized_w
    ]

    if heatmap.size == 0:
        raise RuntimeError("Letterbox crop failed.")

    heatmap = cv2.resize(
        heatmap,
        (original_w, original_h)
    )

    return heatmap, anchor_id, selected_scale, float(
        torch.sigmoid(selected_score).item()
    )

# --------------------------------------------------
# 5. EVALUATE EACH CP IMAGE
# --------------------------------------------------

csv_rows = []

for index, (image_path, label_path) in enumerate(cp_images, start=1):

    print(f"\n[{index}/{len(cp_images)}] {image_path.name}")

    image = cv2.imread(str(image_path))

    if image is None:
        print("Image could not be read. Skipping.")
        continue

    height, width = image.shape[:2]

    # Create union mask of all CP ground-truth boxes
    mask = np.zeros((height, width), dtype=bool)

    with open(label_path, "r") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            if class_id != CLASS_ID:
                continue

            xc, yc, bw, bh = map(float, values[1:])

            x1 = max(0, int((xc - bw / 2) * width))
            y1 = max(0, int((yc - bh / 2) * height))
            x2 = min(width, int((xc + bw / 2) * width))
            y2 = min(height, int((yc + bh / 2) * height))

            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = True

    if not mask.any():
        print("No valid CP box. Skipping.")
        continue

    try:
        heatmap, anchor_id, scale_name, confidence = (
            generate_gradcam(image)
        )
    except Exception as error:
        print("Grad-CAM failed:", error)
        continue

    # Quantitative measurements
    inside = heatmap[mask].astype(float)
    outside = heatmap[~mask].astype(float)

    inside_mean = float(np.mean(inside))
    outside_mean = float(np.mean(outside))

    inside_energy = float(np.sum(inside))
    total_energy = float(np.sum(heatmap))

    activation_percentage = (
        100 * inside_energy / total_energy
        if total_energy > 0 else 0
    )

    ratio = (
        inside_mean / outside_mean
        if outside_mean > 0 else float("inf")
    )

    box_area_percentage = 100 * np.mean(mask)

    # Save heatmap and overlay
    colored = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        image, 0.55, colored, 0.45, 0
    )

    # Draw ground-truth CP boxes
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay, contours, -1, (0, 255, 0), 2
    )

    stem = image_path.stem

    cv2.imwrite(
        str(OUTPUT_DIR / f"{stem}_heatmap.jpg"),
        colored
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{stem}_overlay.jpg"),
        overlay
    )

    csv_rows.append({
        "image": image_path.name,
        "cp_confidence": confidence,
        "anchor": anchor_id,
        "feature_scale": scale_name,
        "inside_mean": inside_mean,
        "outside_mean": outside_mean,
        "inside_outside_ratio": ratio,
        "activation_inside_percent": activation_percentage,
        "cp_box_area_percent": box_area_percentage
    })

    print(f"CP score: {confidence:.4f}")
    print(f"Feature scale: {scale_name}")
    print(f"Mean inside: {inside_mean:.4f}")
    print(f"Mean outside: {outside_mean:.4f}")
    print(f"Inside/outside ratio: {ratio:.4f}")

# --------------------------------------------------
# 6. SAVE CSV AND SUMMARY
# --------------------------------------------------

if not csv_rows:
    raise RuntimeError("No images were successfully evaluated.")

csv_path = OUTPUT_DIR / "cp_gradcam_evaluation.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=csv_rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(csv_rows)

ratios = np.array(
    [row["inside_outside_ratio"] for row in csv_rows],
    dtype=float
)

activation_percentages = np.array(
    [row["activation_inside_percent"] for row in csv_rows],
    dtype=float
)

print("\n======================================")
print("BATCH GRAD-CAM EVALUATION COMPLETED")
print("======================================")

print("Successfully evaluated:", len(csv_rows))
print("Mean inside/outside ratio:", np.mean(ratios))
print("Median inside/outside ratio:", np.median(ratios))
print("Images with ratio > 1:", np.sum(ratios > 1))
print(
    "Mean activation inside boxes (%):",
    np.mean(activation_percentages)
)

print("\nCSV saved:", csv_path)
print("Heatmaps and overlays saved:", OUTPUT_DIR)
