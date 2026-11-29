
import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "runs" / "concealed_training_gpu"
    / "yolov8n_30ep" / "weights" / "best.pt"
)
IMAGE_DIR = ROOT / "dataset" / "concealed_phone.yolov8" / "test" / "images"


class YOLOOutputWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)

        # CAM needs a tensor, not YOLO's tuple/list.
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, list):
            output = output[0]

        return output


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("GPU:", torch.cuda.get_device_name(0))

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    if not image_paths:
        raise FileNotFoundError(f"No test images found: {IMAGE_DIR}")

    detector = YOLO(str(MODEL_PATH))

    # Select an image where the detector finds a box.
    image = None
    result = None
    selected_path = None

    for path in image_paths:
        candidate = cv2.imread(str(path))
        if candidate is None:
            continue

        prediction = detector.predict(
            source=candidate,
            conf=0.25,
            device=0,
            verbose=False
        )[0]

        if prediction.boxes is not None and len(prediction.boxes) > 0:
            image = candidate
            result = prediction
            selected_path = path
            break

    if result is None:
        raise RuntimeError("No detections found in the test images.")

    print("Selected image:", selected_path.name)

    # Use a separate CUDA model for CAM.
    network = detector.model.to("cuda:0").eval()
    wrapped_model = YOLOOutputWrapper(network).eval()
    target_layer = network.model[-2]

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (640, 640))
    tensor = (
        torch.from_numpy(np.ascontiguousarray(resized))
        .float()
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to("cuda:0") / 255.0
    )

    try:
        with EigenCAM(
            model=wrapped_model,
            target_layers=[target_layer]
        ) as cam:
            heatmap = cam(input_tensor=tensor, targets=None)[0]

        print("Heatmap generated successfully.")
        print("Heatmap shape:", heatmap.shape)
        print("CAM model device:", next(network.parameters()).device)

        # Save a basic overlay to verify the result.
        height, width = image.shape[:2]
        heatmap = cv2.resize(heatmap, (width, height))
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        colored = cv2.applyColorMap(
            np.uint8(255 * heatmap),
            cv2.COLORMAP_JET
        )
        overlay = cv2.addWeighted(image, 0.6, colored, 0.4, 0)

        output_dir = ROOT / "outputs" / "gpu_heatmap_test"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{selected_path.stem}_gpu_heatmap.jpg"

        if not cv2.imwrite(str(output_path), overlay):
            raise RuntimeError(f"Could not save: {output_path}")

        print("Saved heatmap:", output_path.resolve())

    finally:
        del tensor
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
