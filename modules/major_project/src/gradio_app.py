
import time
import threading
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from integrated_webcam import (
    PhoneDetector,
    VISIBLE_MODEL,
    CONCEALED_MODEL,
    IMAGE_SIZE,
    VISIBLE_CONF,
    CONCEALED_CONF,
    HEATMAP_LEVEL,
)


# =========================================================
# PHONEGUARD AI - CONFIGURATION
# =========================================================

APP_TITLE = "PHONEGUARD AI"
SRC_DIR = Path(__file__).resolve().parent

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

model_lock = threading.Lock()
previous_time = time.time()
smoothed_fps = 0.0


# =========================================================
# MODEL PATH RESOLUTION
# =========================================================

def resolve_model_path(model_path):
    path = Path(model_path)

    if path.is_file():
        return str(path.resolve())

    src_path = SRC_DIR / path

    if src_path.is_file():
        return str(src_path.resolve())

    raise FileNotFoundError(
        f"Model file not found: {model_path}\n"
        f"Also checked: {src_path}"
    )


# =========================================================
# LOAD BOTH TRAINED DETECTORS
# =========================================================

visible_detector = None
concealed_detector = None
model_error = None


def load_detectors():
    global visible_detector, concealed_detector, model_error

    try:
        visible_path = resolve_model_path(VISIBLE_MODEL)
        concealed_path = resolve_model_path(CONCEALED_MODEL)

        visible_detector = PhoneDetector(
            visible_path,
            "visible",
            IMAGE_SIZE,
            VISIBLE_CONF,
            DEVICE,
        )

        concealed_detector = PhoneDetector(
            concealed_path,
            "concealed",
            IMAGE_SIZE,
            CONCEALED_CONF,
            DEVICE,
        )

        model_error = None

    except Exception as exc:
        model_error = str(exc)
        print("MODEL INITIALIZATION ERROR:", model_error)


load_detectors()


# =========================================================
# FRAME PROCESSING
# =========================================================

def process_frame(rgb_frame, show_heatmap):
    global previous_time, smoothed_fps

    if rgb_frame is None:
        return None, "Waiting for webcam frames..."

    if model_error:
        return (
            rgb_frame,
            "MODEL ERROR\n\n"
            f"{model_error}\n\n"
            "Check your model paths and detector initialization.",
        )

    try:
        # Gradio webcam images are RGB.
        # The existing OpenCV detector expects BGR.
        frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR,
        )

        output = frame.copy()

        # ---------------------------------------------
        # VISIBLE PHONE DETECTION
        # ---------------------------------------------

        with model_lock:
            visible_boxes, visible_confidences = (
                visible_detector.detect(frame)
            )

            # -----------------------------------------
            # CONCEALED PHONE DETECTION
            # -----------------------------------------

            concealed_boxes, concealed_confidences = (
                concealed_detector.detect(frame)
            )

            # -----------------------------------------
            # OPTIONAL EIGENCAM HEATMAPS
            # -----------------------------------------

            visible_heatmap = None
            concealed_heatmap = None

            if show_heatmap:
                if (
                    visible_boxes is not None
                    and len(visible_boxes) > 0
                ):
                    visible_heatmap = (
                        visible_detector.heatmap(frame.shape)
                    )

                if (
                    concealed_boxes is not None
                    and len(concealed_boxes) > 0
                ):
                    concealed_heatmap = (
                        concealed_detector.heatmap(frame.shape)
                    )

            # -----------------------------------------
            # DRAW DETECTIONS
            # -----------------------------------------

            if (
                visible_boxes is not None
                and len(visible_boxes) > 0
            ):
                visible_detector.draw(
                    output,
                    visible_boxes,
                    visible_confidences,
                    visible_heatmap,
                )

            if (
                concealed_boxes is not None
                and len(concealed_boxes) > 0
            ):
                concealed_detector.draw(
                    output,
                    concealed_boxes,
                    concealed_confidences,
                    concealed_heatmap,
                )

        # ---------------------------------------------
        # DETECTION COUNTS
        # ---------------------------------------------

        visible_count = (
            len(visible_boxes)
            if visible_boxes is not None
            else 0
        )

        concealed_count = (
            len(concealed_boxes)
            if concealed_boxes is not None
            else 0
        )

        total_count = visible_count + concealed_count

        if visible_count and concealed_count:
            status = "VISIBLE + CONCEALED PHONES DETECTED"
        elif visible_count:
            status = "VISIBLE PHONE DETECTED"
        elif concealed_count:
            status = "CONCEALED PHONE DETECTED"
        else:
            status = "NO PHONE DETECTED"

        # ---------------------------------------------
        # FPS CALCULATION
        # ---------------------------------------------

        now = time.time()
        elapsed = max(now - previous_time, 1e-6)
        instantaneous_fps = 1.0 / elapsed

        if smoothed_fps == 0:
            smoothed_fps = instantaneous_fps
        else:
            smoothed_fps = (
                0.8 * smoothed_fps
                + 0.2 * instantaneous_fps
            )

        previous_time = now

        # ---------------------------------------------
        # TOP STATUS BANNER
        # ---------------------------------------------

        banner_color = (
            (0, 145, 65)
            if total_count > 0
            else (45, 45, 60)
        )

        cv2.rectangle(
            output,
            (0, 0),
            (output.shape[1], 48),
            banner_color,
            -1,
        )

        cv2.putText(
            output,
            status,
            (12, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # ---------------------------------------------
        # RETURN FRAME AND LIVE STATISTICS
        # ---------------------------------------------

        output_rgb = cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB,
        )

        stats = (
            f"STATUS: {status}\n\n"
            f"Visible phone detections: {visible_count}\n"
            f"Concealed phone detections: {concealed_count}\n"
            f"Total detections: {total_count}\n\n"
            f"Processing FPS: {smoothed_fps:.1f}\n"
            f"Device: {DEVICE}\n"
            f"Image size: {IMAGE_SIZE}\n"
            f"Visible confidence threshold: {VISIBLE_CONF}\n"
            f"Concealed confidence threshold: {CONCEALED_CONF}\n"
            f"EigenCAM: {'ON' if show_heatmap else 'OFF'}"
        )

        return output_rgb, stats

    except Exception as exc:
        print("FRAME PROCESSING ERROR:", repr(exc))

        return (
            rgb_frame,
            f"DETECTION ERROR\n\n{type(exc).__name__}: {exc}",
        )


# =========================================================
# WEBSITE DESIGN
# =========================================================

CSS = """
.gradio-container {
    background: #0b1020 !important;
    color: #edf2ff !important;
    max-width: 1500px !important;
}

#main-title {
    text-align: center;
    color: #60a5fa;
}

#main-subtitle {
    text-align: center;
    color: #a8b6d8;
}

.panel {
    background: #141e33;
    border: 1px solid #293858;
    border-radius: 14px;
    padding: 16px;
}

footer {
    display: none !important;
}
"""


with gr.Blocks(
    title="PHONEGUARD AI",
    theme=gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
    ),
    css=CSS,
) as app:

    gr.Markdown(
        """
        # PHONEGUARD AI
        ### Explainable AI-Based Mobile Phone Detection System

        Real-time phone detection powered by your existing YOLO models.
        """,
        elem_id="main-title",
    )

    with gr.Row():
        with gr.Column(scale=3):
            gr.Markdown("### Live Detection")

            webcam = gr.Image(
                sources=["webcam"],
                type="numpy",
                streaming=True,
                label="Webcam Input",
                height=430,
            )

            detected_frame = gr.Image(
                type="numpy",
                label="Detection Output",
                height=430,
            )

        with gr.Column(scale=2):
            gr.Markdown("### Detection Dashboard")

            statistics = gr.Textbox(
                label="Live Detection Statistics",
                value=(
                    "Waiting for webcam frames...\n\n"
                    f"Device: {DEVICE}"
                ),
                lines=13,
                interactive=False,
            )

            heatmap_toggle = gr.Checkbox(
                label="Enable EigenCAM heatmaps",
                value=True,
                info=(
                    "Heatmaps visualize model attention "
                    "when detections are present."
                ),
            )

            gr.Markdown(
                f"""
                ### Model Configuration

                - Image size: `{IMAGE_SIZE}`
                - Visible threshold: `{VISIBLE_CONF}`
                - Concealed threshold: `{CONCEALED_CONF}`
                - Heatmap level: `{HEATMAP_LEVEL}`
                - Compute device: `{DEVICE}`

                ### How to use

                1. Allow webcam access in your browser.
                2. Hold a phone clearly in front of the camera.
                3. Check the annotated output and detection counts.
                4. Toggle EigenCAM to inspect model attention.
                """
            )

    gr.Markdown(
        """
        ---
        **PHONEGUARD AI** | Real-time detection and explainable AI
        """
    )

    webcam.stream(
        fn=process_frame,
        inputs=[webcam, heatmap_toggle],
        outputs=[detected_frame, statistics],
        stream_every=0.1,
        time_limit=3600,
    )


# =========================================================
# LAUNCH WEBSITE
# =========================================================

if __name__ == "__main__":
    print("=" * 55)
    print("PHONEGUARD AI")
    print("Compute device:", DEVICE)
    print("Visible model:", VISIBLE_MODEL)
    print("Concealed model:", CONCEALED_MODEL)

    if model_error:
        print("Model error:", model_error)
    else:
        print("Both detection models initialized.")

    print("=" * 55)

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )