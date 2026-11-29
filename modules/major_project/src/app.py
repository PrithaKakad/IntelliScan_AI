
import av
import cv2
import numpy as np
import streamlit as st

from pathlib import Path
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from cam_explainer import YOLOv8CAM
from concealed_cam import ConcealedYOLOCAM


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

VISIBLE_MODEL_PATH = ROOT / "models" / "best.pt"

CONCEALED_MODEL_PATH = (
    ROOT
    / "runs"
    / "concealed_training"
    / "yolov8n_30ep"
    / "weights"
    / "best.pt"
)


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Mobile Phone Detection System",
    page_icon="📱",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #777777;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .explanation-card {
        padding: 14px;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.35);
        margin-top: 8px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    """
    <div class="main-title">
        Explainable AI Based Mobile Phone Detection System
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Visible and concealed mobile phone detection
        with Explainable AI-based visual interpretation
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# CHECK MODEL FILES
# =========================================================

if not VISIBLE_MODEL_PATH.exists():
    st.error(
        f"Visible model not found:\n{VISIBLE_MODEL_PATH}"
    )
    st.stop()

if not CONCEALED_MODEL_PATH.exists():
    st.error(
        f"Concealed model not found:\n{CONCEALED_MODEL_PATH}"
    )
    st.stop()


# =========================================================
# LOAD DETECTION MODELS
# =========================================================

@st.cache_resource
def load_detection_models():

    visible_model = YOLO(
        str(VISIBLE_MODEL_PATH)
    )

    concealed_model = YOLO(
        str(CONCEALED_MODEL_PATH)
    )

    return visible_model, concealed_model


visible_model, concealed_model = load_detection_models()


# =========================================================
# LOAD XAI MODELS
# =========================================================

@st.cache_resource
def load_xai_models():

    visible_cam = YOLOv8CAM(
        str(VISIBLE_MODEL_PATH)
    )

    concealed_cam = ConcealedYOLOCAM(
        str(CONCEALED_MODEL_PATH)
    )

    return visible_cam, concealed_cam


visible_cam, concealed_cam = load_xai_models()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("System Controls")

confidence_threshold = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05
)

st.sidebar.markdown("---")

st.sidebar.write("Visible Phone Model: YOLO")
st.sidebar.write("Concealed Phone Model: YOLO")
st.sidebar.write("XAI Method: EigenCAM")
st.sidebar.write("Processing: CPU")

st.sidebar.markdown("---")

st.sidebar.caption(
    "The confidence threshold controls which detections "
    "are accepted by the system."
)


# =========================================================
# HELPER: GET HIGHEST CONFIDENCE DETECTION
# =========================================================

def get_best_detection(results):

    best_confidence = None
    best_box = None

    for result in results:

        if result.boxes is None or len(result.boxes) == 0:
            continue

        confidences = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        best_index = int(np.argmax(confidences))

        best_confidence = float(
            confidences[best_index]
        )

        best_box = (
            result.boxes.xyxy[best_index]
            .detach()
            .cpu()
            .numpy()
        )

    return best_confidence, best_box


# =========================================================
# HELPER: DRAW EXPLANATION LABEL
# =========================================================

def draw_explanation_label(
    image,
    box,
    confidence,
    label,
    color
):

    if box is None:
        return image

    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return image

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    label_text = (
        f"{label} | Confidence: {confidence:.2f}"
    )

    explanation_text = "CAM: highlighted detection region"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1

    (label_width, label_height), _ = cv2.getTextSize(
        label_text,
        font,
        font_scale,
        thickness
    )

    (explanation_width, explanation_height), _ = cv2.getTextSize(
        explanation_text,
        font,
        font_scale,
        thickness
    )

    box_width = max(
        label_width,
        explanation_width
    ) + 12

    box_height = label_height + explanation_height + 18

    text_y = y1 - box_height - 5

    if text_y < 0:
        text_y = min(
            y1 + 5,
            height - box_height - 5
        )

    text_x = min(
        x1,
        max(0, width - box_width)
    )

    cv2.rectangle(
        image,
        (text_x, text_y),
        (
            min(width - 1, text_x + box_width),
            min(height - 1, text_y + box_height)
        ),
        color,
        -1
    )

    cv2.putText(
        image,
        label_text,
        (text_x + 6, text_y + label_height + 5),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        explanation_text,
        (
            text_x + 6,
            text_y + label_height + explanation_height + 12
        ),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    return image


# =========================================================
# DETECTION FUNCTION
# =========================================================

def detect_frame(
    frame,
    confidence_threshold
):

    visible_results = visible_model.predict(
        source=frame,
        conf=confidence_threshold,
        device="cpu",
        verbose=False
    )

    concealed_results = concealed_model.predict(
        source=frame,
        conf=confidence_threshold,
        device="cpu",
        verbose=False
    )

    # Get the highest-confidence detection from each model.

    visible_confidence, visible_box = get_best_detection(
        visible_results
    )

    concealed_confidence, concealed_box = get_best_detection(
        concealed_results
    )

    visible_detected = visible_box is not None
    concealed_detected = concealed_box is not None

    # Start with original frame.
    output = frame.copy()

    # Draw visible detection.
    if visible_detected:

        output = draw_explanation_label(
            output,
            visible_box,
            visible_confidence,
            "VISIBLE MOBILE",
            (0, 255, 0)
        )

    # Draw concealed detection.
    if concealed_detected:

        output = draw_explanation_label(
            output,
            concealed_box,
            concealed_confidence,
            "CONCEALED MOBILE",
            (0, 165, 255)
        )

    return (
        output,
        visible_detected,
        concealed_detected,
        visible_confidence,
        concealed_confidence,
        visible_box,
        concealed_box
    )


# =========================================================
# PHOTO XAI
# =========================================================

def generate_photo_xai(
    frame,
    visible_detected,
    concealed_detected,
    visible_box,
    concealed_box,
    visible_confidence,
    concealed_confidence
):

    visible_heatmap = None
    concealed_heatmap = None

    # -----------------------------------------------------
    # VISIBLE PHONE XAI
    # -----------------------------------------------------

    if visible_detected and visible_box is not None:

        try:

            visible_heatmap, _ = (
                visible_cam.generate_heatmap(
                    frame,
                    detected_box=visible_box,
                    confidence=visible_confidence
                )
            )

        except Exception as e:

            print("Visible XAI error:", e)

    # -----------------------------------------------------
    # CONCEALED PHONE XAI
    # -----------------------------------------------------

    if concealed_detected and concealed_box is not None:

        try:

            concealed_heatmap, _ = (
                concealed_cam.generate_heatmap(
                    frame,
                    detected_box=concealed_box,
                    confidence=concealed_confidence
                )
            )

        except Exception as e:

            print("Concealed XAI error:", e)

    return (
        visible_heatmap,
        concealed_heatmap
    )


# =========================================================
# XAI EXPLANATION TEXT
# =========================================================

def show_xai_explanation(
    detection_type,
    confidence
):

    st.markdown(
        f"""
        <div class="explanation-card">
            <b>Prediction:</b> {detection_type}<br>
            <b>Confidence:</b> {confidence:.2f}<br>
            <b>Highlighted region:</b>
            Detected bounding-box region<br>
            <b>Explanation method:</b> EigenCAM
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "The heatmap shows model activation within the detected "
        "region. It is a visual explanation of model activation, "
        "not proof of the object's identity or the exact features "
        "used for the prediction."
    )


# =========================================================
# LIVE VIDEO PROCESSOR
# =========================================================

class PhoneDetectionProcessor(VideoProcessorBase):

    def __init__(self):

        self.frame_count = 0

        self.visible_heatmap = None
        self.concealed_heatmap = None

        self.last_visible_detected = False
        self.last_concealed_detected = False

        self.last_visible_confidence = None
        self.last_concealed_confidence = None

        self.last_visible_box = None
        self.last_concealed_box = None

    def transform(self, frame):

        self.frame_count += 1

        image = frame.to_ndarray(
            format="bgr24"
        )

        # -------------------------------------------------
        # DETECTION
        # -------------------------------------------------

        (
            output,
            visible_detected,
            concealed_detected,
            visible_confidence,
            concealed_confidence,
            visible_box,
            concealed_box
        ) = detect_frame(
            image,
            confidence_threshold
        )

        self.last_visible_detected = visible_detected
        self.last_concealed_detected = concealed_detected

        self.last_visible_confidence = visible_confidence
        self.last_concealed_confidence = concealed_confidence

        self.last_visible_box = visible_box
        self.last_concealed_box = concealed_box

        # -------------------------------------------------
        # XAI
        #
        # Generate CAM periodically to reduce CPU load.
        # -------------------------------------------------

        if self.frame_count % 30 == 0:

            # Visible XAI
            if visible_detected and visible_box is not None:

                try:

                    self.visible_heatmap, _ = (
                        visible_cam.generate_heatmap(
                            image,
                            detected_box=visible_box,
                            confidence=visible_confidence
                        )
                    )

                except Exception as e:

                    print("Live visible XAI error:", e)
                    self.visible_heatmap = None

            else:

                self.visible_heatmap = None

            # Concealed XAI
            if concealed_detected and concealed_box is not None:

                try:

                    self.concealed_heatmap, _ = (
                        concealed_cam.generate_heatmap(
                            image,
                            detected_box=concealed_box,
                            confidence=concealed_confidence
                        )
                    )

                except Exception as e:

                    print("Live concealed XAI error:", e)
                    self.concealed_heatmap = None

            else:

                self.concealed_heatmap = None

        # -------------------------------------------------
        # STATUS
        # -------------------------------------------------

        if visible_detected and concealed_detected:

            status = "VISIBLE + CONCEALED PHONE DETECTED"

        elif visible_detected:

            status = "VISIBLE PHONE DETECTED"

        elif concealed_detected:

            status = "CONCEALED PHONE DETECTED"

        else:

            status = "NO PHONE DETECTED"

        # -------------------------------------------------
        # STATUS BAR
        # -------------------------------------------------

        cv2.rectangle(
            output,
            (10, 10),
            (min(750, output.shape[1] - 10), 65),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            output,
            status,
            (25, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # -------------------------------------------------
        # CONFIDENCE DISPLAY
        # -------------------------------------------------

        y = 95

        if visible_confidence is not None:

            cv2.putText(
                output,
                f"Visible confidence: {visible_confidence:.2f}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            y += 30

        if concealed_confidence is not None:

            cv2.putText(
                output,
                f"Concealed confidence: {concealed_confidence:.2f}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2,
                cv2.LINE_AA
            )

        # -------------------------------------------------
        # RETURN LIVE FRAME
        # -------------------------------------------------

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# =========================================================
# MODE SELECTION
# =========================================================

st.markdown("### Select Detection Mode")

mode = st.radio(
    "Choose how you want to use the system:",
    [
        "Capture Photo",
        "Live Video"
    ],
    horizontal=True
)


# =========================================================
# PHOTO MODE
# =========================================================

if mode == "Capture Photo":

    st.markdown("---")
    st.subheader("Capture Image")

    camera_image = st.camera_input(
        "Take a photo using the webcam"
    )

    if camera_image is not None:

        # -------------------------------------------------
        # READ IMAGE
        # -------------------------------------------------

        bytes_data = camera_image.getvalue()

        image_array = np.frombuffer(
            bytes_data,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            st.error(
                "Unable to read the captured image."
            )

            st.stop()

        # -------------------------------------------------
        # DETECTION
        # -------------------------------------------------

        with st.spinner("Detecting mobile phones..."):

            (
                output,
                visible_detected,
                concealed_detected,
                visible_confidence,
                concealed_confidence,
                visible_box,
                concealed_box
            ) = detect_frame(
                frame,
                confidence_threshold
            )

        # -------------------------------------------------
        # XAI GENERATION
        # -------------------------------------------------

        with st.spinner(
            "Generating localized XAI heatmaps..."
        ):

            (
                visible_heatmap,
                concealed_heatmap
            ) = generate_photo_xai(
                frame,
                visible_detected,
                concealed_detected,
                visible_box,
                concealed_box,
                visible_confidence,
                concealed_confidence
            )

        # -------------------------------------------------
        # DETECTION STATUS
        # -------------------------------------------------

        st.markdown("---")
        st.subheader("Detection Status")

        if visible_detected and concealed_detected:

            st.error(
                "VISIBLE + CONCEALED PHONE DETECTED"
            )

        elif visible_detected:

            st.error(
                "VISIBLE PHONE DETECTED"
            )

        elif concealed_detected:

            st.warning(
                "CONCEALED PHONE DETECTED"
            )

        else:

            st.success(
                "NO PHONE DETECTED"
            )

        # -------------------------------------------------
        # DETECTION RESULT
        # -------------------------------------------------

        st.markdown("---")
        st.subheader("Detection Result")

        st.image(
            cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        st.caption(
            "Bounding boxes show the detected regions. "
            "The labels display the predicted detection type "
            "and confidence."
        )

        # -------------------------------------------------
        # CONFIDENCE METRICS
        # -------------------------------------------------

        st.markdown("---")
        st.subheader("Detection Confidence")

        col1, col2 = st.columns(2)

        with col1:

            if visible_confidence is not None:

                st.metric(
                    "Visible Phone Confidence",
                    f"{visible_confidence:.2f}"
                )

            else:

                st.metric(
                    "Visible Phone Confidence",
                    "Not detected"
                )

        with col2:

            if concealed_confidence is not None:

                st.metric(
                    "Concealed Phone Confidence",
                    f"{concealed_confidence:.2f}"
                )

            else:

                st.metric(
                    "Concealed Phone Confidence",
                    "Not detected"
                )

        # -------------------------------------------------
        # XAI RESULTS
        # -------------------------------------------------

        st.markdown("---")
        st.subheader("Explainable AI Results")

        xai_col1, xai_col2 = st.columns(2)

        # Visible XAI
        with xai_col1:

            st.markdown("#### Visible Phone XAI")

            if visible_heatmap is not None:

                st.image(
                    cv2.cvtColor(
                        visible_heatmap,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

                show_xai_explanation(
                    "Visible Mobile Phone",
                    visible_confidence
                )

            else:

                st.info(
                    "No visible phone detection or heatmap available."
                )

        # Concealed XAI
        with xai_col2:

            st.markdown("#### Concealed Phone XAI")

            if concealed_heatmap is not None:

                st.image(
                    cv2.cvtColor(
                        concealed_heatmap,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

                show_xai_explanation(
                    "Concealed Mobile Phone",
                    concealed_confidence
                )

            else:

                st.info(
                    "No concealed phone detection or heatmap available."
                )

        # -------------------------------------------------
        # XAI INTERPRETATION
        # -------------------------------------------------

        st.markdown("---")
        st.subheader("How to Interpret the Heatmap")

        st.write(
            """
            - The bounding box identifies the region detected by YOLO.
            - The EigenCAM heatmap visualizes model activation in that region.
            - Warmer heatmap areas indicate stronger relative activation.
            - The confidence value represents the detector's confidence
              in its prediction.
            """
        )

        st.warning(
            "Important: EigenCAM is a visual activation method. "
            "The highlighted region does not independently prove "
            "which visual feature caused the detection."
        )


# =========================================================
# LIVE VIDEO MODE
# =========================================================

else:

    st.markdown("---")
    st.subheader("Live Video Detection")

    st.info(
        "Start the camera below. The system continuously detects "
        "visible and concealed mobile phones. Detection boxes "
        "include confidence labels and a short CAM-region explanation. "
        "Heatmaps are refreshed periodically when detections are present."
    )

    webrtc_ctx = webrtc_streamer(
        key="mobile-phone-detection",
        video_processor_factory=PhoneDetectionProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.markdown("---")
    st.subheader("Live XAI Explanation")

    st.info(
        "The live camera window displays the detection boxes and "
        "confidence values. Localized EigenCAM heatmaps are generated "
        "periodically for detected objects. The photo mode displays "
        "the heatmap images directly."
    )

    st.caption(
        "For genuine concealed-phone detection, the concealed model "
        "must be evaluated using the type of sensor imagery on which "
        "it was trained. An ordinary RGB webcam cannot see through clothing."
    )
