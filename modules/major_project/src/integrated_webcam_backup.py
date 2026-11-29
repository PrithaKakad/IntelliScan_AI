
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Existing visible-phone detector
VISIBLE_MODEL = ROOT / "models" / "best.pt"

# Newly trained concealed-phone detector
CONCEALED_MODEL = (
    ROOT
    / "runs"
    / "concealed_training_gpu"
    / "yolov8n_30ep"
    / "weights"
    / "best.pt"
)


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    # Check model files
    if not VISIBLE_MODEL.is_file():
        raise FileNotFoundError(
            f"Visible model not found: {VISIBLE_MODEL}"
        )

    if not CONCEALED_MODEL.is_file():
        raise FileNotFoundError(
            f"Concealed model not found: {CONCEALED_MODEL}"
        )

    # Select GPU when available
    device = 0 if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("CUDA unavailable. Using CPU.")

    print("Loading visible-phone model...")
    visible_model = YOLO(str(VISIBLE_MODEL))

    print("Loading concealed-phone model...")
    concealed_model = YOLO(str(CONCEALED_MODEL))

    print("Visible classes:", visible_model.names)
    print("Concealed classes:", concealed_model.names)

    # Open webcam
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

            # ------------------------------------------
            # VISIBLE-PHONE DETECTION
            # ------------------------------------------

            visible_result = visible_model.predict(
                source=frame,
                conf=0.50,
                imgsz=640,
                device=device,
                verbose=False
            )[0]

            # ------------------------------------------
            # CONCEALED-PHONE PATTERN DETECTION
            # ------------------------------------------

            concealed_result = concealed_model.predict(
                source=frame,
                conf=0.50,
                imgsz=640,
                device=device,
                verbose=False
            )[0]

            output = frame.copy()

            visible_detected = (
                visible_result.boxes is not None
                and len(visible_result.boxes) > 0
            )

            concealed_detected = (
                concealed_result.boxes is not None
                and len(concealed_result.boxes) > 0
            )

            # ------------------------------------------
            # DRAW VISIBLE DETECTIONS
            # ------------------------------------------

            if visible_detected:
                output = visible_result.plot(img=output)

            # ------------------------------------------
            # DRAW CONCEALED-MODEL DETECTIONS
            # ------------------------------------------

            if concealed_detected:
                boxes = concealed_result.boxes

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = (
                        boxes.xyxy[i].detach().cpu().numpy().astype(int)
                    )

                    confidence = float(boxes.conf[i].item())

                    cv2.rectangle(
                        output,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 255),
                        2
                    )

                    label = f"Concealed-model pattern {confidence:.2f}"

                    cv2.putText(
                        output,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 0, 255),
                        2
                    )

            # ------------------------------------------
            # SYSTEM STATUS
            # ------------------------------------------

            if visible_detected and concealed_detected:
                status = "VISIBLE + CONCEALED-MODEL DETECTION"
            elif visible_detected:
                status = "VISIBLE PHONE DETECTED"
            elif concealed_detected:
                status = "CONCEALED-MODEL DETECTION"
            else:
                status = "NO PHONE DETECTED"

            color = (
                (0, 0, 255)
                if visible_detected or concealed_detected
                else (0, 255, 0)
            )

            cv2.rectangle(
                output, (10, 10), (output.shape[1] - 10, 55),
                (30, 30, 30), -1
            )

            cv2.putText(
                output,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2
            )

            cv2.imshow(
                "Integrated Mobile Phone Detection",
                output
            )

            # Press Q to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
