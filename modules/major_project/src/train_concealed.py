from pathlib import Path
from ultralytics import YOLO


def main():
    ROOT = Path(__file__).resolve().parents[1]

    DATA = ROOT / "dataset" / "concealed_phone.yolov8" / "data.yaml"

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(DATA),
        epochs=30,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        patience=8,
        save=True,
        project=str(ROOT / "runs" / "concealed_training"),
        name="yolov8n_30ep"
    )


if __name__ == "__main__":
    main()