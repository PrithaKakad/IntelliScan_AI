
import time
from pathlib import Path

import cv2
import streamlit as st
import torch

from integrated_webcam import (
    PhoneDetector,
    WebcamStream,
    VISIBLE_MODEL,
    CONCEALED_MODEL,
    IMAGE_SIZE,
    VISIBLE_CONF,
    CONCEALED_CONF,
    HEATMAP_LEVEL,
    CAM_INDEX,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PHONEGUARD AI",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1020;
        color: #edf2ff;
    }

    [data-testid="stSidebar"] {
        background-color: #111a2e;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #60a5fa;
    }

    .subtitle {
        color: #a8b6d8;
        font-size: 15px;
        margin-bottom: 22px;
    }

    div[data-testid="stMetric"] {
        background: #141e33;
        border: 1px solid #293858;
        border-radius: 12px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">📱 PHONEGUARD AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Explainable AI Based Mobile Phone Detection System'
    '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.header("Detection Settings")

    show_heatmap = st.checkbox(
        "Show EigenCAM heatmaps",
        value=True,
    )

    st.divider()

    st.subheader("Model Configuration")
    st.write(f"Image size: {IMAGE_SIZE}")
    st.write(f"Visible confidence: {VISIBLE_CONF}")
    st.write(f"Concealed confidence: {CONCEALED_CONF}")
    st.write(f"Heatmap level: {HEATMAP_LEVEL}")

    st.divider()
    st.caption("Camera starts automatically when the app opens.")


# =========================================================
# CHECK MODELS AND GPU
# =========================================================

if not Path(VISIBLE_MODEL).is_file():
    st.error(f"Visible model not found: {VISIBLE_MODEL}")
    st.stop()

if not Path(CONCEALED_MODEL).is_file():
    st.error(f"Concealed model not found: {CONCEALED_MODEL}")
    st.stop()

if not torch.cuda.is_available():
    st.error(
        "CUDA is unavailable. Activate your GPU environment "
        "and check your PyTorch CUDA installation."
    )
    st.stop()


# =========================================================
# LOAD DETECTORS
# =========================================================

@st.cache_resource
def load_detectors():
    device = torch.device("cuda:0")

    visible_detector = PhoneDetector(
        VISIBLE_MODEL,
        "visible",
        IMAGE_SIZE,
        VISIBLE_CONF,
        device,
    )

    concealed_detector = PhoneDetector(
        CONCEALED_MODEL,
        "concealed",
        IMAGE_SIZE,
        CONCEALED_CONF,
        device,
    )

    return visible_detector, concealed_detector


try:
    with st.spinner("Loading YOLO detection models..."):
        visible_detector, concealed_detector = load_detectors()
except Exception as exc:
    st.error(f"Unable to load the detection models: {exc}")
    st.stop()


# =========================================================
# AUTOMATIC WEBCAM INITIALIZATION
# =========================================================

if "camera" not in st.session_state:
    st.session_state.camera = None

if "fps" not in st.session_state:
    st.session_state.fps = 0.0

if "previous_time" not in st.session_state:
    st.session_state.previous_time = time.time()

if "camera_error" not in st.session_state:
    st.session_state.camera_error = None


def initialize_camera():
    if st.session_state.camera is None:
        camera = WebcamStream(CAM_INDEX)
        camera.start()
        st.session_state.camera = camera


try:
    initialize_camera()
except Exception as exc:
    st.session_state.camera_error = str(exc)


# =========================================================
# DASHBOARD LAYOUT
# =========================================================

video_column, stats_column = st.columns([3, 1])

with video_column:
    st.subheader("🔴 Live Detection")
    video_placeholder = st.empty()

with stats_column:
    st.subheader("📊 Statistics")
    fps_placeholder = st.empty()
    visible_placeholder = st.empty()
    concealed_placeholder = st.empty()
    status_placeholder = st.empty()


# =========================================================
# LIVE DETECTION
# =========================================================

@st.fragment(run_every=0.1)
def render_live_detection():

    if st.session_state.camera_error:
        st.error(
            f"Unable to start the webcam: "
            f"{st.session_state.camera_error}"
        )
        return

    camera = st.session_state.camera

    if camera is None:
        st.info("Initializing webcam...")
        return

    try:
        frame = camera.read()
    except Exception as exc:
        st.error(f"Webcam read error: {exc}")
        return

    if isinstance(frame, tuple) and len(frame) == 2:
        success, frame = frame

        if not success:
            st.warning("Waiting for webcam frames...")
            return

    if frame is None:
        st.warning(
            "No webcam frame received. Check your camera connection "
            "and close other applications using the webcam."
        )
        return

    try:
        # Preserve the original BGR frame for YOLO.
        output = frame.copy()

        # Run the two existing detectors.
        visible_boxes, visible_confidences = (
            visible_detector.detect(frame)
        )

        concealed_boxes, concealed_confidences = (
            concealed_detector.detect(frame)
        )

        visible_heatmap = None
        concealed_heatmap = None

        # Reuse activations captured by each detector.
        if show_heatmap:
            if visible_boxes is not None and len(visible_boxes) > 0:
                visible_heatmap = visible_detector.heatmap(
                    frame.shape
                )

            if concealed_boxes is not None and len(concealed_boxes) > 0:
                concealed_heatmap = concealed_detector.heatmap(
                    frame.shape
                )

        # Draw the detections using the existing detector methods.
        if visible_boxes is not None and len(visible_boxes) > 0:
            visible_detector.draw(
                output,
                visible_boxes,
                visible_confidences,
                visible_heatmap,
            )

        if concealed_boxes is not None and len(concealed_boxes) > 0:
            concealed_detector.draw(
                output,
                concealed_boxes,
                concealed_confidences,
                concealed_heatmap,
            )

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

        if visible_count > 0 and concealed_count > 0:
            status = "VISIBLE + CONCEALED PHONE DETECTED"
        elif visible_count > 0:
            status = "VISIBLE PHONE DETECTED"
        elif concealed_count > 0:
            status = "CONCEALED PHONE DETECTED"
        else:
            status = "NO PHONE DETECTED"

        # Smooth the displayed processing FPS.
        now = time.time()
        elapsed = max(
            now - st.session_state.previous_time,
            1e-6,
        )

        st.session_state.fps = (
            0.9 * st.session_state.fps
            + 0.1 * (1.0 / elapsed)
        )

        st.session_state.previous_time = now

        # Status banner.
        banner_color = (
            (0, 150, 0)
            if visible_count > 0 or concealed_count > 0
            else (50, 50, 50)
        )

        cv2.rectangle(
            output,
            (0, 0),
            (output.shape[1], 42),
            banner_color,
            -1,
        )

        cv2.putText(
            output,
            status,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Convert BGR to RGB for Streamlit.
        output_rgb = cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB,
        )

        video_placeholder.image(
            output_rgb,
            channels="RGB",
            use_container_width=True,
        )

        fps_placeholder.metric(
            "Processing FPS",
            f"{st.session_state.fps:.1f}",
        )

        visible_placeholder.metric(
            "Visible detections",
            visible_count,
        )

        concealed_placeholder.metric(
            "Concealed detections",
            concealed_count,
        )

        status_placeholder.info(status)

    except Exception as exc:
        st.error(f"Detection/display error: {exc}")


render_live_detection()
