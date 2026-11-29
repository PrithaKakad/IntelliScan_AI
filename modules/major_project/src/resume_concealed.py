from pathlib import Path
from ultralytics import YOLO


def main():
    ROOT = Path(__file__).resolve().parents[1]

    LAST = ROOT / "runs" / "concealed_training" / "yolov8n_30ep" / "weights" / "last.pt"

    model = YOLO(str(LAST))

    model.train(
        resume=True,
        device="cpu",
        workers=0
    )


if __name__ == "__main__":
    main()