
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "runs" / "concealed_training_gpu"
    / "yolov8n_30ep" / "weights" / "best.pt"
)

IMAGE_DIR = (
    ROOT / "dataset" / "concealed_phone.yolov8"
    / "test" / "images"
)

OUTPUT_DIR = ROOT / "outputs" / "concealed_heatmaps"


# --------------------------------------------------
# YOLO OUTPUT WRAPPER
# --------------------------------------------------

class YOLOOutputWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)

        if isinstance(output, tuple):
            output = output[0]

        if isinstance(output, list):
            output = output[0]

        return output


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Test image folder not found: {IMAGE_DIR}"
        )

    device = 0 if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Using CPU for detection.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in image_extensions
    )

    if not images:
        raise FileNotFoundError(
            f"No test images found in {IMAGE_DIR}"
        )

    # Load trained concealed-phone detector.
    detector = YOLO(str(MODEL_PATH))

    # Find the first image with a detection.
    selected_image = None
    selected_result = None
    selected_path = None

    for path in images:

        image = cv2.imread(str(path))

        if image is None:
            continue

        result = detector.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device=device,
            verbose=False
        )[0]

        if result.boxes is not None and len(result.boxes) > 0:
            selected_image = image
            selected_result = result
            selected_path = path
            break

    if selected_result is None:
        print("No detections found in the test images.")
        print("No heatmap was generated.")
        return

    print("Selected image:", selected_path.name)

    # Select the highest-confidence detection.
    best_index = int(
        selected_result.boxes.conf.argmax().item()
    )

    box = (
        selected_result.boxes.xyxy[best_index]
        .detach().cpu().numpy().astype(int)
    )

    confidence = float(
        selected_result.boxes.conf[best_index].item()
    )

    print("Detection confidence:", round(confidence, 3))

    # --------------------------------------------------
    # PREPARE IMAGE FOR EIGENCAM
    # --------------------------------------------------

    net = detector.model.to("cpu").eval()

    target_layer = net.model[-2]

    wrapped_model = YOLOOutputWrapper(net).eval()

    rgb = cv2.cvtColor(
        selected_image, cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(rgb, (640, 640))

    tensor = torch.from_numpy(
        np.ascontiguousarray(resized)
    ).float()

    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    tensor = tensor / 255.0

    # --------------------------------------------------
    # GENERATE EIGENCAM
    # --------------------------------------------------

    with EigenCAM(
        model=wrapped_model,
        target_layers=[target_layer]
    ) as cam:

        grayscale_cam = cam(
            input_tensor=tensor,
            targets=None
        )[0]

    # Resize CAM to original image dimensions.
    height, width = selected_image.shape[:2]

    grayscale_cam = cv2.resize(
        grayscale_cam, (width, height)
    )

    grayscale_cam = np.maximum(grayscale_cam, 0)

    max_value = grayscale_cam.max()

    if max_value > 0:
        grayscale_cam = grayscale_cam / max_value

    # --------------------------------------------------
    # LOCALIZE HEATMAP TO DETECTED BOX
    # --------------------------------------------------

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        print("Invalid detection box; cannot save heatmap.")
        return

    localized_cam = np.zeros(
        (height, width), dtype=np.float32
    )

    localized_cam[y1:y2, x1:x2] = (
        grayscale_cam[y1:y2, x1:x2]
    )

    # --------------------------------------------------
    # CREATE HEATMAP OVERLAY
    # --------------------------------------------------

    heatmap = cv2.applyColorMap(
        np.uint8(255 * localized_cam),
        cv2.COLORMAP_JET
    )

    overlay = selected_image.copy()

    original_roi = selected_image[y1:y2, x1:x2]
    heatmap_roi = heatmap[y1:y2, x1:x2]

    overlay[y1:y2, x1:x2] = cv2.addWeighted(
        original_roi, 0.55,
        heatmap_roi, 0.45,
        0
    )

    # Draw detection bounding box.
    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = f"Concealed Phone: {confidence:.2f}"

    cv2.putText(
        overlay,
        label,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    output_path = (
        OUTPUT_DIR / f"{selected_path.stem}_heatmap.jpg"
    )

    if not cv2.imwrite(str(output_path), overlay):
        raise RuntimeError(
            f"Failed to save heatmap: {output_path}"
        )

    # Save raw heatmap separately as well.
    raw_path = (
        OUTPUT_DIR / f"{selected_path.stem}_raw_cam.jpg"
    )

    raw_heatmap = cv2.applyColorMap(
        np.uint8(255 * grayscale_cam),
        cv2.COLORMAP_JET
    )

    cv2.imwrite(str(raw_path), raw_heatmap)

    print("Saved overlay:", output_path.resolve())
    print("Saved raw heatmap:", raw_path.resolve())
    print("Heatmap generation completed.")


if __name__ == "__main__":
    main()
