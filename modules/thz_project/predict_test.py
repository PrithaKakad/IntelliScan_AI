from pathlib import Path
from ultralytics import YOLO

BASE = Path(r"D:\THZ_Project\THZ_Project")

MODEL = BASE / "runs" / "detect" / "thz_yolo11n-2" / "weights" / "best.pt"
SOURCE = BASE / "THZ_SPLIT" / "images" / "test"

model = YOLO(str(MODEL))

model.predict(
    source=str(SOURCE),
    imgsz=416,
    conf=0.25,
    iou=0.7,
    device=0,
    save=True,
    save_txt=True,
    save_conf=True,
    project=str(BASE / "runs" / "detect"),
    name="thz_test_predictions",
    exist_ok=True
)

print("\nPrediction visualization completed.")
print("Results:", BASE / "runs" / "detect" / "thz_test_predictions")
