from pathlib import Path
from ultralytics import YOLO
import torch

BASE = Path(r"D:\THZ_Project\THZ_Project")
DATA = BASE / "thz_data.yaml"

# Check dataset configuration
if not DATA.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA}")

for split in ["train", "val", "test"]:
    folder = BASE / "THZ_SPLIT" / "images" / split
    if not folder.exists():
        raise FileNotFoundError(f"Missing dataset folder: {folder}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available. Training stopped.")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Starting YOLO training...")

# Load pretrained nano model
model = YOLO("yolo11n.pt")

# Train
results = model.train(
    data=str(DATA),
    epochs=50,
    imgsz=416,
    batch=2,
    device=0,
    workers=0,
    project=str(BASE / "runs" / "detect"),
    name="thz_yolo11n",
    pretrained=True,
    patience=15,
    save=True,
    save_period=10,
    plots=True,
    amp=True,
    cache=False,
    close_mosaic=10,
    seed=42,
    deterministic=True
)

print("\nTRAINING COMPLETED!")
print("Results saved at:", BASE / "runs" / "detect" / "thz_yolo11n")
print("Best model:", BASE / "runs" / "detect" / "thz_yolo11n" / "weights" / "best.pt")
