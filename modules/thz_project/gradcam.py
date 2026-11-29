
# ============================================================
# THz OBJECT DETECTION - GRAD-CAM VISUALIZATION
# YOLO11n | CP (CELL PHONE)
# ============================================================

# SECTION 1: IMPORT LIBRARIES

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


# ============================================================
# SECTION 2: PROJECT CONFIGURATION
# ============================================================

BASE = Path(r"D:\THZ_Project\THZ_Project")

MODEL_PATH = BASE / "runs" / "detect" / "thz_yolo11n-2" / "weights" / "best.pt"

IMAGE_NAME = "D_P_F3_KC_V_LL_CP_V_RL_back_0910151943.jpg"

IMAGE_PATH = BASE / "THZ_SPLIT" / "images" / "test" / IMAGE_NAME

OUTPUT_DIR = BASE / "runs" / "detect" / "gradcam"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 416

CLASS_ID = 2  # CP = Cell Phone


# ============================================================
# SECTION 3: CHECK FILES
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")


# ============================================================
# SECTION 4: LOAD TRAINED YOLO11 MODEL
# ============================================================

model = YOLO(str(MODEL_PATH))

net = model.model
net.eval()

device = next(net.parameters()).device

for parameter in net.parameters():
    parameter.requires_grad_(True)

print("Model loaded successfully.")
print("Device:", device)


# ============================================================
# SECTION 5: LOAD ORIGINAL THz IMAGE
# ============================================================

original_image = cv2.imread(str(IMAGE_PATH))

if original_image is None:
    raise ValueError("Unable to read input image.")

original_h, original_w = original_image.shape[:2]

print("\nOriginal image dimensions:")
print("Width:", original_w)
print("Height:", original_h)


# ============================================================
# SECTION 6: RUN NORMAL YOLO PREDICTION
# ============================================================

results = model.predict(
    source=str(IMAGE_PATH),
    imgsz=IMG_SIZE,
    conf=0.01,
    iou=0.7,
    device=0,
    rect=False,
    verbose=False
)

print("\nReal image predictions:")

for box in results[0].boxes:
    cls = int(box.cls.item())
    confidence = float(box.conf.item())

    print(
        f"{model.names[cls]} "
        f"Confidence: {confidence:.4f}"
    )


# ============================================================
# SECTION 7: PREPROCESS IMAGE
# ============================================================

letterbox = LetterBox(
    new_shape=(IMG_SIZE, IMG_SIZE),
    auto=False,
    stride=32
)

processed = letterbox(image=original_image)

processed = cv2.cvtColor(
    processed,
    cv2.COLOR_BGR2RGB
)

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

print("\nInput tensor shape:", input_tensor.shape)


# ============================================================
# SECTION 8: IDENTIFY STRONGEST CP PREDICTION
# ============================================================

scale_ranges = [
    (0, 2704, 16, "P3"),
    (2704, 3380, 19, "P4"),
    (3380, 3549, 22, "P5")
]

with torch.enable_grad():

    initial_output = net(input_tensor)

    scores = initial_output[1]["scores"]

    cp_scores = scores[0, CLASS_ID, :]

    anchor_id = int(torch.argmax(cp_scores).item())

    selected_score = cp_scores[anchor_id]

    print("\nSelected class:", model.names[CLASS_ID])
    print("Selected anchor:", anchor_id)

    print("Raw class score:", selected_score.item())

    print(
        "Sigmoid score:",
        torch.sigmoid(selected_score).item()
    )


# ============================================================
# SECTION 9: SELECT CORRECT YOLO FEATURE LAYER
# ============================================================

selected_layer = None
selected_scale = None

for start, end, layer_index, scale_name in scale_ranges:

    if start <= anchor_id < end:

        selected_layer = net.model[layer_index]
        selected_scale = scale_name
        break

if selected_layer is None:
    raise RuntimeError("Feature layer not identified.")

print("Selected feature scale:", selected_scale)


# ============================================================
# SECTION 10: CAPTURE ACTIVATIONS AND GRADIENTS
# ============================================================

activations = []
gradients = []


def forward_hook(module, inputs, output_tensor):

    activations.append(output_tensor)

    output_tensor.register_hook(
        lambda grad: gradients.append(grad)
    )


hook = selected_layer.register_forward_hook(forward_hook)


# ============================================================
# SECTION 11: DETECTION-SPECIFIC BACKPROPAGATION
# ============================================================

try:

    net.zero_grad(set_to_none=True)

    with torch.enable_grad():

        output = net(input_tensor)

        scores = output[1]["scores"]

        target_score = scores[0, CLASS_ID, anchor_id]

        target_score.backward()

finally:

    hook.remove()


if len(activations) == 0 or len(gradients) == 0:
    raise RuntimeError("Grad-CAM activations or gradients missing.")

activation = activations[0].detach()
gradient = gradients[0].detach()

print("\nActivation shape:", activation.shape)
print("Gradient shape:", gradient.shape)

print(
    "Gradient absolute mean:",
    gradient.abs().mean().item()
)


# ============================================================
# SECTION 12: CALCULATE GRAD-CAM
# ============================================================

weights = gradient.mean(
    dim=(2, 3),
    keepdim=True
)

cam = (weights * activation).sum(
    dim=1,
    keepdim=True
)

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


# ============================================================
# SECTION 13: REMOVE LETTERBOX PADDING
# ============================================================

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
    raise RuntimeError("Heatmap crop failed.")

heatmap = cv2.resize(
    heatmap,
    (original_w, original_h)
)

print("\nLetterbox padding removed.")
print("Corrected heatmap shape:", heatmap.shape)


# ============================================================
# SECTION 14: CREATE COLORED HEATMAP
# ============================================================

colored_heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)


# ============================================================
# SECTION 15: OVERLAY ON ORIGINAL IMAGE
# ============================================================

overlay = cv2.addWeighted(
    original_image,
    0.55,
    colored_heatmap,
    0.45,
    0
)


# ============================================================
# SECTION 16: DRAW CP PREDICTION BOX
# ============================================================

for box in results[0].boxes:

    cls = int(box.cls.item())

    if cls == CLASS_ID:

        confidence = float(box.conf.item())

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            overlay,
            f"CP {confidence:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


# ============================================================
# SECTION 17: SAVE GRAD-CAM IMAGES
# ============================================================

heatmap_path = OUTPUT_DIR / "CP_gradcam_heatmap.jpg"

overlay_path = OUTPUT_DIR / "CP_gradcam_overlay.jpg"

cv2.imwrite(
    str(heatmap_path),
    colored_heatmap
)

cv2.imwrite(
    str(overlay_path),
    overlay
)


# ============================================================
# SECTION 18: DISPLAY FINAL RESULTS
# ============================================================

print("\n==========================================")
print("GRAD-CAM COMPLETED SUCCESSFULLY")
print("==========================================")

print("Image:", IMAGE_NAME)
print("Class:", model.names[CLASS_ID])
print("Feature scale:", selected_scale)
print("Selected anchor:", anchor_id)

print("\nHeatmap saved:")
print(heatmap_path)

print("\nOverlay saved:")
print(overlay_path)

print("\n==========================================")
