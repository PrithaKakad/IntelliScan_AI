
import cv2
import threading
from pathlib import Path

from ultralytics import YOLO

from cam_explainer import YOLOv8CAM
from concealed_cam import ConcealedYOLOCAM


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# MODEL PATHS
# ============================================================

VISIBLE_MODEL_PATH = (
    ROOT / "models" / "best.pt"
)

CONCEALED_MODEL_PATH = (
    ROOT
    / "runs"
    / "concealed_training"
    / "yolov8n_30ep"
    / "weights"
    / "best.pt"
)


# ============================================================
# LOAD DETECTION MODELS
# ============================================================

visible_model = YOLO(
    str(VISIBLE_MODEL_PATH)
)

concealed_model = YOLO(
    str(CONCEALED_MODEL_PATH)
)


# ============================================================
# LOAD XAI MODELS
# ============================================================

visible_cam = YOLOv8CAM(
    str(VISIBLE_MODEL_PATH)
)

concealed_cam = ConcealedYOLOCAM(
    str(CONCEALED_MODEL_PATH)
)


# ============================================================
# XAI STATE
# ============================================================

visible_xai_image = None
concealed_xai_image = None

visible_xai_running = False
concealed_xai_running = False

visible_xai_done = False
concealed_xai_done = False

xai_lock = threading.Lock()


# ============================================================
# VISIBLE XAI THREAD
# ============================================================

def generate_visible_xai(frame):

    global visible_xai_image
    global visible_xai_running
    global visible_xai_done

    try:

        print("Generating visible-phone XAI...")

        heatmap, confidence = (
            visible_cam.generate_heatmap(frame)
        )

        with xai_lock:
            visible_xai_image = heatmap

        print("Visible-phone XAI ready.")

    except Exception as e:

        print(
            "Visible XAI error:",
            e
        )

    finally:

        visible_xai_running = False
        visible_xai_done = True


# ============================================================
# CONCEALED XAI THREAD
# ============================================================

def generate_concealed_xai(
    frame,
    box,
    confidence
):

    global concealed_xai_image
    global concealed_xai_running
    global concealed_xai_done

    try:

        print(
            "Generating concealed-phone XAI..."
        )

        heatmap, _ = (
            concealed_cam.generate_heatmap(
                frame,
                detected_box=box,
                confidence=confidence
            )
        )

        with xai_lock:
            concealed_xai_image = heatmap

        print(
            "Concealed-phone XAI ready."
        )

    except Exception as e:

        print(
            "Concealed XAI error:",
            e
        )

    finally:

        concealed_xai_running = False
        concealed_xai_done = True


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print(
        "ERROR: Could not open webcam."
    )

    exit()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print(
            "ERROR: Could not read webcam frame."
        )

        break


    # ========================================================
    # VISIBLE PHONE DETECTION
    # ========================================================

    visible_results = visible_model.predict(
        source=frame,
        conf=0.50,
        device="cpu",
        verbose=False
    )


    # ========================================================
    # CONCEALED PHONE DETECTION
    # ========================================================

    concealed_results = concealed_model.track(
        source=frame,
        conf=0.35,
        iou=0.5,
        persist=True,
        device="cpu",
        verbose=False
    )


    # ========================================================
    # DISPLAY FRAME
    # ========================================================

    output = frame.copy()

    visible_detected = False
    concealed_detected = False

    concealed_box = None
    concealed_confidence = None


    # ========================================================
    # PROCESS VISIBLE DETECTIONS
    # ========================================================

    for result in visible_results:

        if (
            result.boxes is not None
            and len(result.boxes) > 0
        ):

            visible_detected = True

        output = result.plot(
            img=output
        )


    # ========================================================
    # PROCESS CONCEALED DETECTIONS
    # ========================================================

    for result in concealed_results:

        if (
            result.boxes is not None
            and len(result.boxes) > 0
        ):

            concealed_detected = True

            # Select highest-confidence detection
            confidences = (
                result.boxes.conf
                .cpu()
                .numpy()
            )

            best_index = int(
                confidences.argmax()
            )

            concealed_box = (
                result
                .boxes
                .xyxy[best_index]
                .cpu()
                .numpy()
            )

            concealed_confidence = float(
                confidences[best_index]
            )

        output = result.plot(
            img=output
        )


    # ========================================================
    # AUTOMATIC VISIBLE XAI
    # ========================================================

    if (
        visible_detected
        and not visible_xai_running
        and not visible_xai_done
    ):

        visible_xai_running = True

        xai_frame = frame.copy()

        threading.Thread(
            target=generate_visible_xai,
            args=(xai_frame,),
            daemon=True
        ).start()


    # ========================================================
    # AUTOMATIC CONCEALED XAI
    # ========================================================

    if (
        concealed_detected
        and concealed_box is not None
        and not concealed_xai_running
        and not concealed_xai_done
    ):

        concealed_xai_running = True

        xai_frame = frame.copy()

        xai_box = concealed_box.copy()

        xai_confidence = (
            concealed_confidence
        )

        threading.Thread(
            target=generate_concealed_xai,
            args=(
                xai_frame,
                xai_box,
                xai_confidence
            ),
            daemon=True
        ).start()


    # ========================================================
    # RESET VISIBLE XAI WHEN PHONE DISAPPEARS
    # ========================================================

    if not visible_detected:

        visible_xai_done = False

        with xai_lock:
            visible_xai_image = None


    # ========================================================
    # RESET CONCEALED XAI WHEN PHONE DISAPPEARS
    # ========================================================

    if not concealed_detected:

        concealed_xai_done = False

        with xai_lock:
            concealed_xai_image = None


    # ========================================================
    # STATUS
    # ========================================================

    if (
        visible_detected
        and concealed_detected
    ):

        status = (
            "VISIBLE + CONCEALED PHONE DETECTED"
        )

    elif visible_detected:

        status = (
            "VISIBLE PHONE DETECTED"
        )

    elif concealed_detected:

        status = (
            "CONCEALED PHONE DETECTED"
        )

    else:

        status = "NO PHONE DETECTED"


    # ========================================================
    # STATUS COLOR
    # ========================================================

    if (
        visible_detected
        or concealed_detected
    ):

        status_color = (
            0,
            0,
            255
        )

    else:

        status_color = (
            0,
            255,
            0
        )


    # ========================================================
    # DRAW STATUS
    # ========================================================

    cv2.putText(
        output,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        status_color,
        2
    )


    # ========================================================
    # XAI STATUS
    # ========================================================

    if (
        visible_xai_running
        or concealed_xai_running
    ):

        cv2.putText(
            output,
            "Generating XAI...",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    elif (
        visible_xai_image is not None
        or concealed_xai_image is not None
    ):

        cv2.putText(
            output,
            "XAI Explanation Available",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


    # ========================================================
    # LIVE WEBCAM
    # ========================================================

    cv2.imshow(
        "Integrated Mobile Phone Detection",
        output
    )


    # ========================================================
    # SHOW VISIBLE XAI
    # ========================================================

    with xai_lock:

        current_visible_xai = (
            visible_xai_image
        )

        current_concealed_xai = (
            concealed_xai_image
        )


    if current_visible_xai is not None:

        cv2.imshow(
            "Visible Phone XAI Heatmap",
            current_visible_xai
        )


    # ========================================================
    # SHOW CONCEALED XAI
    # ========================================================

    if current_concealed_xai is not None:

        cv2.imshow(
            "Concealed Phone XAI Heatmap",
            current_concealed_xai
        )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

