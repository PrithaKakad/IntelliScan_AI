from pathlib import Path
from ultralytics import YOLO

BASE = Path(r"D:\THZ_Project\THZ_Project")
MODEL = BASE / "runs" / "detect" / "thz_yolo11n-2" / "weights" / "best.pt"
DATA = BASE / "thz_data.yaml"

if not MODEL.exists():
    raise FileNotFoundError(f"Model not found: {MODEL}")

print("Loading trained model:", MODEL)

model = YOLO(str(MODEL))

print("\nEvaluating on unseen TEST dataset...")

metrics = model.val(
    data=str(DATA),
    split="test",
    imgsz=416,
    batch=2,
    device=0,
    workers=0,
    plots=True,
    project=str(BASE / "runs" / "detect"),
    name="thz_test_evaluation"
)

print("\n========== FINAL TEST RESULTS ==========")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("========================================")
