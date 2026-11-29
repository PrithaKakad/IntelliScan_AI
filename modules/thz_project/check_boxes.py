
from pathlib import Path
from ultralytics import YOLO

BASE = Path(r"D:\THZ_Project\THZ_Project")

MODEL_PATH = BASE / "runs/detect/thz_yolo11n-2/weights/best.pt"

IMAGE_NAME = "D_P_F3_KC_V_LL_CP_V_RL_back_0910151943.jpg"

IMAGE_PATH = BASE / "THZ_SPLIT" / "images" / "test" / IMAGE_NAME
LABEL_PATH = BASE / "THZ_SPLIT" / "labels" / "test" / IMAGE_NAME.replace(".jpg", ".txt")

model = YOLO(str(MODEL_PATH))

results = model.predict(
    source=str(IMAGE_PATH),
    imgsz=416,
    conf=0.01,
    device=0,
    rect=False,
    verbose=False
)

print("\nPREDICTED BOXES (pixel coordinates):")

for box in results[0].boxes:
    cls = int(box.cls.item())
    confidence = float(box.conf.item())
    x1, y1, x2, y2 = box.xyxy[0].tolist()

    print(
        f"Class: {model.names[cls]}, "
        f"Confidence: {confidence:.4f}, "
        f"Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )

print("\nGROUND TRUTH BOXES (normalized coordinates):")

if LABEL_PATH.exists():
    for line in LABEL_PATH.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            continue

        cls, x, y, w, h = map(float, values)

        print(
            f"Class: {model.names[int(cls)]}, "
            f"Center: ({x:.4f}, {y:.4f}), "
            f"Width: {w:.4f}, Height: {h:.4f}"
        )
else:
    print("Ground-truth label file not found.")

print("\nBounding-box inspection completed.")
