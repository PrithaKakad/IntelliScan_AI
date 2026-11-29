
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Path to the newly trained concealed-phone model
MODEL_PATH = (
    ROOT
    / "runs"
    / "concealed_training_gpu"
    / "yolov8n_30ep"
    / "weights"
    / "best.pt"
)


def main():
    # Check GPU availability
    if not torch.cuda.is_available():
        print("ERROR: CUDA is unavailable. Check your GPU environment.")
        return

    if not MODEL_PATH.is_file():
        print(f"ERROR: Model not found: {MODEL_PATH}")
        return

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading concealed-phone model...")

    model = YOLO(str(MODEL_PATH))
    print("Model classes:", model.names)

    # Open the default webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Webcam started. Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("ERROR: Could not read webcam frame.")
                break

            # Detect concealed-phone patterns using the GPU
            results = model.predict(
                source=frame,
                conf=0.50,
                iou=0.50,
                device=0,
                verbose=False
            )

            # Draw predicted bounding boxes and confidence scores
            annotated_frame = results[0].plot()

            cv2.imshow(
                "Concealed Phone Detection - GPU",
                annotated_frame
            )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
