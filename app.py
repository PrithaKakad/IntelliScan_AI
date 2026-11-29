
from pathlib import Path
from datetime import datetime
import time
import requests
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from modules.common.detector import detection_engine
from modules.common.mobile_detector import mobile_detection_engine
from modules.common.xai_explainer import xai_explainer
from modules.common.live_camera import MobileCameraProcessor


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIRS = {
    "combined": ROOT / "outputs" / "major_project" / "combined",
    "thz": ROOT / "outputs" / "thz_project",
}

THZ_TEST_IMAGES = (
    ROOT / "datasets" / "thz_project" / "split"
    / "images" / "test"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="IntelliScan AI",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 0;
    }
    .subtitle {
        color: #9CA3AF;
        font-size: 15px;
        margin-bottom: 20px;
    }
    .explanation-card {
        background-color: rgba(128,128,128,0.10);
        padding: 14px;
        border-radius: 10px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">🔍 IntelliScan AI</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">'
    'Integrated Object Detection and Explainable Artificial Intelligence'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Detection Configuration")

selected_mode = st.sidebar.selectbox(
    "Select Detection Mode",
    [
        "Combined Mobile Detection",
        "THz Object Detection",
    ],
)

mode = (
    "combined"
    if selected_mode == "Combined Mobile Detection"
    else "thz"
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.05, 0.95, 0.25, 0.05,
)

iou = st.sidebar.slider(
    "IoU Threshold",
    0.10, 0.90, 0.45, 0.05,
)

image_size = st.sidebar.selectbox(
    "Image Size",
    [416, 512, 640, 768],
    index=2,
)

enable_xai = st.sidebar.checkbox(
    "Generate XAI Heatmaps",
    value=True,
)

st.sidebar.divider()
st.sidebar.caption("YOLO + EigenCAM")
st.sidebar.caption("Python | PyTorch | Streamlit")


# ============================================================
# METERED TURN CONFIGURATION
# ============================================================

@st.cache_data(ttl=300)
def get_metered_ice_servers(domain, api_key):
    """
    Retrieve ICE server configuration from Metered.

    Credentials are cached for five minutes to avoid relying
    on potentially expired TURN credentials for too long.
    """

    response = requests.get(
        f"https://{domain}/api/v1/turn/credentials",
        params={"apiKey": api_key},
        timeout=15,
    )

    response.raise_for_status()

    servers = response.json()

    if isinstance(servers, dict):
        servers = servers.get("iceServers", [])

    if not isinstance(servers, list) or not servers:
        raise ValueError("Metered returned no ICE servers")

    return servers


def get_rtc_configuration():
    """
    Use Metered TURN servers when Streamlit secrets are available.

    On a local machine without secrets.toml, use Google's
    public STUN server instead.

    If Metered is unavailable, fall back to STUN.
    """

    fallback = {
        "iceServers": [
            {
                "urls": ["stun:stun.l.google.com:19302"]
            }
        ]
    }

    try:
        # Accessing st.secrets can raise an exception when
        # no local secrets.toml file exists.
        secrets = st.secrets

        domain = secrets.get("METERED_DOMAIN", "")
        api_key = secrets.get("METERED_TURN_API_KEY", "")

        # No Metered credentials: use STUN fallback.
        if not domain or not api_key:
            return fallback

        # Retrieve Metered ICE servers.
        servers = get_metered_ice_servers(
            domain,
            api_key,
        )

        return {
            "iceServers": servers
        }

    except Exception as error:
        # Do not stop the application if Metered is unavailable.
        print(
            "Metered TURN unavailable: "
            f"{type(error).__name__}: {error}"
        )

        return fallback


# ============================================================
# DETECTION HELPERS
# ============================================================

def run_detection(image, selected_mode):
    """Run the requested detection model or combined mobile models."""

    if selected_mode == "combined":
        return mobile_detection_engine.detect(
            image=image,
            confidence=confidence,
            iou=iou,
            image_size=image_size,
        )

    return detection_engine.detect(
        image=image,
        mode="thz",
        confidence=confidence,
        iou=iou,
        image_size=image_size,
    )


def generate_xai(result, selected_mode, force=False):
    """
    Generate explanations.

    Combined mobile detections are separated by their originating model
    before calling the corresponding XAI explainer.
    """

    if not force and not enable_xai:
        return []

    detections = result["detections"]

    if not detections:
        return []

    explanations = [None] * len(detections)

    if selected_mode == "combined":
        model_groups = {
            "visible": [],
            "concealed": [],
        }

        for index, detection in enumerate(detections):
            model_mode = detection.get("model_mode")

            if model_mode in model_groups:
                model_groups[model_mode].append((index, detection))

        for model_mode, group in model_groups.items():
            if not group:
                continue

            indices = [item[0] for item in group]
            model_detections = [item[1] for item in group]

            try:
                model_explanations = xai_explainer.explain_all(
                    image_rgb=result["original_image"],
                    detections=model_detections,
                    mode=model_mode,
                )

                for index, explanation in zip(
                    indices,
                    model_explanations,
                ):
                    explanations[index] = explanation

            except Exception as error:
                st.warning(
                    f"{model_mode.title()} XAI failed: "
                    f"{type(error).__name__}: {error}"
                )

    else:
        try:
            explanations = xai_explainer.explain_all(
                image_rgb=result["original_image"],
                detections=detections,
                mode="thz",
            )
        except Exception as error:
            st.warning(
                f"XAI generation failed: "
                f"{type(error).__name__}: {error}"
            )
            return []

    return explanations


def save_rgb(image_array, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(path),
        cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR),
    )


def save_detection_outputs(result, explanations, selected_mode):
    output_dir = OUTPUT_DIRS[selected_mode]
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    annotated_path = output_dir / f"annotated_{timestamp}.jpg"
    save_rgb(result["annotated_image"], annotated_path)

    heatmap_paths = []

    for index, item in enumerate(explanations, start=1):
        if not item:
            continue

        heatmap = item.get("heatmap")

        if heatmap is not None:
            path = output_dir / f"heatmap_{timestamp}_{index}.jpg"
            save_rgb(heatmap, path)
            heatmap_paths.append(path)

    return annotated_path, heatmap_paths


def display_detection_details(detections, explanations=None):
    explanations = explanations or []

    for index, detection in enumerate(detections):
        with st.expander(
            f'{detection["class_name"]} — '
            f'{detection["confidence_percent"]:.2f}% confidence',
            expanded=True,
        ):
            bbox = detection["bbox"]

            st.write(f'**Class:** {detection["class_name"]}')
            st.write(
                f'**Confidence:** '
                f'{detection["confidence_percent"]:.2f}%'
            )

            if detection.get("model_mode"):
                st.write(
                    f'**Detection Model:** '
                    f'{detection["model_mode"].title()} Mobile Model'
                )

            st.write(
                f'**Bounding Box:** '
                f'({bbox["x1"]}, {bbox["y1"]}) to '
                f'({bbox["x2"]}, {bbox["y2"]})'
            )

            if index < len(explanations):
                item = explanations[index]

                if item:
                    st.markdown("#### XAI Explanation")
                    st.markdown(
                        '<div class="explanation-card">'
                        f'{item.get("explanation", "No explanation available.")}'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    if item.get("heatmap") is not None:
                        st.image(
                            item["heatmap"],
                            caption="Activation Heatmap",
                            use_container_width=True,
                        )


def display_result_summary(result, selected_mode):
    st.markdown("## Detection Results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Detections",
        result["total_detections"],
    )

    c2.metric(
        "Inference Time",
        f'{result["inference_time_ms"]:.2f} ms',
    )

    c3.metric(
        "Detection Mode",
        "Combined Mobile" if selected_mode == "combined" else "THz",
    )

    if selected_mode == "combined":
        visible_count = result["counts"].get("Visible Mobile", 0)
        concealed_count = result["counts"].get("Concealed Mobile", 0)

        count1, count2 = st.columns(2)
        count1.metric("Visible Mobiles", visible_count)
        count2.metric("Concealed Mobiles", concealed_count)

    elif result["counts"]:
        columns = st.columns(min(4, len(result["counts"])))

        for index, (name, count) in enumerate(result["counts"].items()):
            columns[index % len(columns)].metric(name, count)


# ============================================================
# IMAGE DETECTION
# ============================================================

def perform_image_detection(image, selected_mode):
    with st.spinner("Running detection models..."):
        result = run_detection(image, selected_mode)

    explanations = generate_xai(result, selected_mode)

    annotated_path, _ = save_detection_outputs(
        result,
        explanations,
        selected_mode,
    )

    display_result_summary(result, selected_mode)

    if not result["detections"]:
        st.warning(
            "No objects detected. Try another image or lower "
            "the confidence threshold."
        )

        with open(annotated_path, "rb") as file:
            st.download_button(
                "Download Detection Image",
                file.read(),
                file_name=annotated_path.name,
                mime="image/jpeg",
            )

        return

    st.markdown("### Annotated Image")

    st.image(
        result["annotated_image"],
        use_container_width=True,
    )

    st.markdown("### Detection Details")

    display_detection_details(
        result["detections"],
        explanations,
    )

    with open(annotated_path, "rb") as file:
        st.download_button(
            "Download Annotated Image",
            file.read(),
            file_name=annotated_path.name,
            mime="image/jpeg",
        )

    st.success(f"Result saved to {annotated_path}")


# ============================================================
# IMAGE UPLOAD TAB
# ============================================================

def render_image_upload(selected_mode):
    st.markdown("## Upload Image")

    if selected_mode == "combined":
        st.info(
            "Both visible-mobile and concealed-mobile models will "
            "analyse the uploaded image."
        )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key=f"image_upload_{selected_mode}",
    )

    if uploaded_file is None:
        st.info("Upload an image to start detection.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.asarray(image)
    except Exception as error:
        st.error(f"Unable to read image: {error}")
        return

    left, right = st.columns([2, 1])

    with left:
        st.image(
            image_array,
            caption="Uploaded Image",
            use_container_width=True,
        )

    with right:
        st.markdown("### Image Information")
        st.write(f"**Filename:** {uploaded_file.name}")
        st.write(f"**Dimensions:** {image.width} × {image.height}")

    if st.button(
        "🚀 Run Image Detection",
        type="primary",
        use_container_width=True,
        key=f"image_detect_{selected_mode}",
    ):
        perform_image_detection(image, selected_mode)


# ============================================================
# LIVE WEBCAM TAB
# ============================================================

def render_live_camera():
    st.markdown("## Real-Time Combined Mobile Detection")

    st.info(
        "Both mobile detection models run simultaneously on every "
        "camera frame. Allow browser camera permission when prompted."
    )

    st.markdown(
        """
        **Detection colours**

        - 🟩 Green: Visible Mobile
        - 🟧 Orange: Concealed Mobile
        """
    )

    camera_context = webrtc_streamer(
        key="intelliscan_combined_mobile_camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: MobileCameraProcessor(
            mode="combined",
            confidence=confidence,
            iou=iou,
            image_size=image_size,
        ),
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        rtc_configuration=get_rtc_configuration(),
        async_processing=True,
    )

    if not camera_context.state.playing:
        st.warning(
            "Camera is not running. Click START and allow camera access."
        )
        return

    processor = camera_context.video_processor

    if processor is None:
        st.info("Waiting for the camera processor...")
        return

    latest = processor.get_latest_result()

    if latest is None:
        st.info("Waiting for the first processed camera frame...")
        return

    if latest["error"]:
        st.error(f'Camera detection error: {latest["error"]}')
        return

    visible_count = latest["counts"].get("Visible Mobile", 0)
    concealed_count = latest["counts"].get("Concealed Mobile", 0)

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Total Mobiles", len(latest["detections"]))
    metric2.metric("Visible Mobiles", visible_count)
    metric3.metric("Concealed Mobiles", concealed_count)

    st.metric(
        "Combined Inference Time",
        f'{latest["inference_time_ms"]:.2f} ms',
    )

    if latest["detections"]:
        st.success("Mobile detection found in the live camera frame.")
        st.markdown("### Live Detection Details")
        display_detection_details(latest["detections"])
    else:
        st.info("No visible or concealed mobile detected in this frame.")

    st.markdown("### Capture Current Frame")

    if st.button(
        "📸 Capture Photo",
        type="primary",
        use_container_width=True,
        key="capture_combined_mobile",
    ):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        output_dir = OUTPUT_DIRS["combined"]
        output_dir.mkdir(parents=True, exist_ok=True)

        photo_path = output_dir / f"live_capture_{timestamp}.jpg"

        save_rgb(latest["annotated_image"], photo_path)

        st.session_state["last_camera_capture"] = {
            "path": str(photo_path),
            "original": latest["original_image"],
            "annotated": latest["annotated_image"],
            "detections": latest["detections"],
        }

        st.session_state["last_camera_capture_mode"] = "combined"

        st.success("Photo captured and saved successfully.")

    capture = st.session_state.get("last_camera_capture")

    if (
        capture
        and st.session_state.get("last_camera_capture_mode") == "combined"
    ):
        st.divider()
        st.markdown("### Last Captured Photo")

        st.image(
            capture["annotated"],
            caption="Captured Combined Detection Frame",
            use_container_width=True,
        )

        if st.button(
            "Generate XAI for Captured Photo",
            key="capture_xai_combined",
        ):
            if not capture["detections"]:
                st.warning(
                    "No detections in this captured frame. "
                    "There is no detected region to explain."
                )
            else:
                with st.spinner("Generating XAI explanations..."):
                    capture_result = {
                        "original_image": capture["original"],
                        "detections": capture["detections"],
                    }

                    explanations = generate_xai(
                        capture_result,
                        "combined",
                        force=True,
                    )

                    for item in explanations:
                        if not item:
                            continue

                        st.write(item.get("explanation", ""))

                        if item.get("heatmap") is not None:
                            st.image(
                                item["heatmap"],
                                caption="Captured Photo XAI Heatmap",
                                use_container_width=True,
                            )

                    timestamp = datetime.now().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )

                    for index, item in enumerate(explanations, 1):
                        if item and item.get("heatmap") is not None:
                            path = (
                                OUTPUT_DIRS["combined"]
                                / f"capture_xai_{timestamp}_{index}.jpg"
                            )
                            save_rgb(item["heatmap"], path)

        with open(capture["path"], "rb") as file:
            st.download_button(
                "Download Captured Photo",
                file.read(),
                file_name=Path(capture["path"]).name,
                mime="image/jpeg",
                key="download_combined_capture",
            )


# ============================================================
# THZ DATASET SIMULATION
# ============================================================

def render_thz_simulation():
    st.markdown("## THz Dataset Simulation")

    if not THZ_TEST_IMAGES.exists():
        st.error(f"THz image directory not found: {THZ_TEST_IMAGES}")
        return

    image_paths = sorted(
        path for path in THZ_TEST_IMAGES.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        st.warning("No THz test images found.")
        return

    st.write(f"Available dataset images: **{len(image_paths)}**")

    speed = st.select_slider(
        "Simulation Speed",
        options=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
        value=1.0,
        format_func=lambda value: f"{value} images/sec",
    )

    simulation_xai = st.checkbox(
        "Generate XAI during simulation",
        value=False,
    )

    if "thz_index" not in st.session_state:
        st.session_state.thz_index = 0
    if "thz_history" not in st.session_state:
        st.session_state.thz_history = []
    if "thz_running" not in st.session_state:
        st.session_state.thz_running = False
    if "thz_total_detections" not in st.session_state:
        st.session_state.thz_total_detections = 0
    if "thz_latest" not in st.session_state:
        st.session_state.thz_latest = None

    start, pause, resume, stop = st.columns(4)

    with start:
        if st.button(
            "▶ Start",
            disabled=st.session_state.thz_running,
        ):
            st.session_state.thz_index = 0
            st.session_state.thz_history = []
            st.session_state.thz_total_detections = 0
            st.session_state.thz_latest = None
            st.session_state.thz_running = True
            st.rerun()

    with pause:
        if st.button(
            "⏸ Pause",
            disabled=not st.session_state.thz_running,
        ):
            st.session_state.thz_running = False
            st.rerun()

    with resume:
        if st.button(
            "▶ Resume",
            disabled=(
                st.session_state.thz_running
                or st.session_state.thz_index == 0
                or st.session_state.thz_index >= len(image_paths)
            ),
        ):
            st.session_state.thz_running = True
            st.rerun()

    with stop:
        if st.button("⏹ Stop"):
            st.session_state.thz_running = False
            st.session_state.thz_index = 0
            st.session_state.thz_latest = None
            st.rerun()

    if st.session_state.thz_running:
        current_index = st.session_state.thz_index

        if current_index < len(image_paths):
            image_path = image_paths[current_index]

            try:
                with st.spinner(f"Processing {image_path.name}..."):
                    image = Image.open(image_path).convert("RGB")

                    result = detection_engine.detect(
                        image=image,
                        mode="thz",
                        confidence=confidence,
                        iou=iou,
                        image_size=image_size,
                    )

                    explanations = []

                    if simulation_xai and result["detections"]:
                        explanations = generate_xai(result, "thz")

                    save_detection_outputs(
                        result,
                        explanations,
                        "thz",
                    )

                st.session_state.thz_latest = {
                    "filename": image_path.name,
                    "result": result,
                    "explanations": explanations,
                }

                st.session_state.thz_history.append({
                    "Image": image_path.name,
                    "Detections": result["total_detections"],
                    "Inference (ms)": round(
                        result["inference_time_ms"], 2
                    ),
                })

                st.session_state.thz_total_detections += (
                    result["total_detections"]
                )

                st.session_state.thz_index += 1

                time.sleep(1.0 / speed)
                st.rerun()

            except Exception as error:
                st.error(
                    f"THz simulation error: "
                    f"{type(error).__name__}: {error}"
                )

                st.session_state.thz_index += 1
                st.rerun()

        else:
            st.session_state.thz_running = False
            st.success("THz dataset simulation completed.")

    processed = st.session_state.thz_index

    m1, m2, m3 = st.columns(3)

    m1.metric("Images Processed", processed)
    m2.metric(
        "Total Detections",
        st.session_state.thz_total_detections,
    )
    m3.metric(
        "Remaining",
        max(0, len(image_paths) - processed),
    )

    st.progress(
        min(processed / len(image_paths), 1.0),
        text=f"{processed}/{len(image_paths)} images processed",
    )

    latest = st.session_state.thz_latest

    if latest:
        result = latest["result"]

        st.markdown("### Latest THz Result")
        st.write(f'**Image:** {latest["filename"]}')

        st.image(
            result["annotated_image"],
            use_container_width=True,
        )

        st.metric("Detections", result["total_detections"])

        display_detection_details(
            result["detections"],
            latest["explanations"],
        )

    if st.session_state.thz_history:
        st.markdown("### Simulation History")

        history_df = pd.DataFrame(st.session_state.thz_history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download THz Simulation History",
            csv_data,
            file_name="thz_simulation_history.csv",
            mime="text/csv",
        )


# ============================================================
# APPLICATION NAVIGATION
# ============================================================

if mode == "combined":
    image_tab, camera_tab = st.tabs(
        [
            "🖼️ Upload Image",
            "📹 Live Camera Detection",
        ]
    )

    with image_tab:
        render_image_upload("combined")

    with camera_tab:
        render_live_camera()

else:
    image_tab, simulation_tab = st.tabs(
        [
            "🖼️ Upload THz Image",
            "🔄 THz Dataset Simulation",
        ]
    )

    with image_tab:
        render_image_upload("thz")

    with simulation_tab:
        render_thz_simulation()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "IntelliScan AI | Combined Mobile Detection | "
    "THz Object Detection | Live Camera | Explainable AI"
)
