from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "concealed_phone.yolov8" / "data_gpu.yaml"
MODEL_PATH = ROOT / "yolov8n.pt"

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Cannot start GPU training.")

    if not DATA.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", DATA)
    print("Training concealed-phone detector...")

    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(DATA),
        epochs=30,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        patience=15,
        amp=True,
        save=True,
        plots=True,
        project=str(ROOT / "runs" / "concealed_training_gpu"),
        name="yolov8n_30ep",
        seed=42,
    )

    print("Training finished.")

if __name__ == "__main__":
    main()
