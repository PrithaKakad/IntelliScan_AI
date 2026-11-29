
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE
    / "runs"
    / "detect"
    / "thz_yolo11n-2"
    / "weights"
    / "best.pt"
)

IMG_SIZE = 416

# YOLO11n detection layer indices
CAM_LAYERS = {
    16: "P3",
    19: "P4",
    22: "P5"
}

# YOLO11n at 416x416
P3_ANCHORS = 2704
P4_END = 3380

# Confirmed dataset mappings
CLASS_NAMES = {
    0: "CK",
    1: "Cigarette Lighter (CL)",
    2: "Cell Phone (CP)",
    3: "GA",
    4: "KC",
    5: "KK",
    6: "Leather Wallet (LW)",
    7: "MD",
    8: "SS",
    9: "UNKNOWN",
    10: "Water Bottle (WB)"
}

st.set_page_config(
    page_title="Explainable AI - Mobile Detection",
    page_icon="🔍",
    layout="wide"
)


# =========================================================
# 2. CUSTOM INTERFACE STYLING
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 750;
        margin-bottom: 3px;
    }

    .subtitle {
        color: #8b949e;
        font-size: 15px;
        margin-bottom: 20px;
    }

    .section-heading {
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
    }

    .explanation-card {
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.3);
        margin-top: 8px;
        margin-bottom: 12px;
    }

    .small-note {
        color: #8b949e;
        font-size: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found:\n{MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))

    return model


# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image_rgb):

    h, w = image_rgb.shape[:2]

    scale = min(
        IMG_SIZE / w,
        IMG_SIZE / h
    )

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(
        image_rgb,
        (nw, nh)
    )

    canvas = np.full(
        (IMG_SIZE, IMG_SIZE, 3),
        114,
        dtype=np.uint8
    )

    left = (IMG_SIZE - nw) // 2
    top = (IMG_SIZE - nh) // 2

    canvas[
        top:top + nh,
        left:left + nw
    ] = resized

    tensor = torch.from_numpy(
        canvas
    ).permute(2, 0, 1)

    tensor = (
        tensor.float()
        .unsqueeze(0)
        / 255.0
    )

    return tensor, scale, left, top, nw, nh


# =========================================================
# 5. DETECTION-SPECIFIC GRAD-CAM
# =========================================================

def generate_gradcam(
    yolo,
    image_rgb,
    class_id,
    detection_box
):

    detector = yolo.model
    layers = detector.model

    h, w = image_rgb.shape[:2]

    tensor, scale, left, top, nw, nh = (
        preprocess_image(image_rgb)
    )

    device = next(detector.parameters()).device

    tensor = tensor.to(device)

    # Convert original detection coordinates
    # into letterboxed image coordinates.

    x1, y1, x2, y2 = map(
        float,
        detection_box
    )

    target_box = torch.tensor(
        [
            x1 * scale + left,
            y1 * scale + top,
            x2 * scale + left,
            y2 * scale + top
        ],
        device=device
    )

    activations = {}
    gradients = {}
    handles = []

    def save_activation(name):

        def hook(module, inputs, output):

            activations[name] = output

            if output.requires_grad:

                output.register_hook(
                    lambda grad: gradients.__setitem__(
                        name,
                        grad
                    )
                )

        return hook

    # Register hooks on YOLO detection feature layers.

    for layer_id, name in CAM_LAYERS.items():

        handles.append(
            layers[layer_id].register_forward_hook(
                save_activation(name)
            )
        )

    try:

        detector.eval()
        detector.zero_grad(set_to_none=True)

        with torch.enable_grad():

            output = detector(tensor)

            predictions = (
                output[0]
                if isinstance(output, tuple)
                else output
            )

            if predictions.ndim != 3:
                raise RuntimeError(
                    "Unexpected YOLO prediction format."
                )

            # Output shape:
            # [batch, 4 + classes, anchors]

            pred = predictions[0].transpose(0, 1)

            pred_boxes = pred[:, :4]

            # Convert XYWH into XYXY.

            pred_xyxy = torch.zeros_like(
                pred_boxes
            )

            pred_xyxy[:, 0] = (
                pred_boxes[:, 0]
                - pred_boxes[:, 2] / 2
            )

            pred_xyxy[:, 1] = (
                pred_boxes[:, 1]
                - pred_boxes[:, 3] / 2
            )

            pred_xyxy[:, 2] = (
                pred_boxes[:, 0]
                + pred_boxes[:, 2] / 2
            )

            pred_xyxy[:, 3] = (
                pred_boxes[:, 1]
                + pred_boxes[:, 3] / 2
            )

            # Calculate IoU with selected detection.

            ix1 = torch.maximum(
                pred_xyxy[:, 0],
                target_box[0]
            )

            iy1 = torch.maximum(
                pred_xyxy[:, 1],
                target_box[1]
            )

            ix2 = torch.minimum(
                pred_xyxy[:, 2],
                target_box[2]
            )

            iy2 = torch.minimum(
                pred_xyxy[:, 3],
                target_box[3]
            )

            intersection = (
                torch.clamp(
                    ix2 - ix1,
                    min=0
                )
                *
                torch.clamp(
                    iy2 - iy1,
                    min=0
                )
            )

            pred_area = (
                torch.clamp(
                    pred_xyxy[:, 2] - pred_xyxy[:, 0],
                    min=0
                )
                *
                torch.clamp(
                    pred_xyxy[:, 3] - pred_xyxy[:, 1],
                    min=0
                )
            )

            target_area = (
                torch.clamp(
                    target_box[2] - target_box[0],
                    min=0
                )
                *
                torch.clamp(
                    target_box[3] - target_box[1],
                    min=0
                )
            )

            iou = intersection / (
                pred_area
                + target_area
                - intersection
                + 1e-7
            )

            class_scores = pred[:, 4 + class_id]

            # Find the internal prediction that
            # best overlaps the selected detection.

            anchor_index = int(
                iou.argmax().item()
            )

            match_iou = float(
                iou[anchor_index].detach().item()
            )

            score = class_scores[anchor_index]

            # Determine corresponding feature scale.

            if anchor_index < P3_ANCHORS:
                selected_layer = "P3"

            elif anchor_index < P4_END:
                selected_layer = "P4"

            else:
                selected_layer = "P5"

            # Backpropagate selected class score.

            score.backward()

        if selected_layer not in gradients:

            raise RuntimeError(
                "Grad-CAM gradients were not captured."
            )

        activation = activations[
            selected_layer
        ].detach()

        gradient = gradients[
            selected_layer
        ].detach()

        # Grad-CAM channel weights.

        weights = gradient.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.relu(
            (weights * activation).sum(dim=1)
        )[0]

        cam = cam.cpu().numpy()

        cam = cv2.resize(
            cam,
            (IMG_SIZE, IMG_SIZE)
        )

        # Remove letterbox padding.

        cam = cam[
            top:top + nh,
            left:left + nw
        ]

        cam = cv2.resize(
            cam,
            (w, h)
        )

        cam = np.maximum(cam, 0)

        # Normalize CAM.

        if cam.max() > 0:

            cam = cam / cam.max()

        # -----------------------------------------
        # STRICT DETECTION REGION MASK
        # -----------------------------------------

        mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        bx1 = max(
            0,
            min(w, int(round(x1)))
        )

        by1 = max(
            0,
            min(h, int(round(y1)))
        )

        bx2 = max(
            0,
            min(w, int(round(x2)))
        )

        by2 = max(
            0,
            min(h, int(round(y2)))
        )

        if bx2 <= bx1 or by2 <= by1:

            raise RuntimeError(
                "Invalid detection bounding box."
            )

        mask[
            by1:by2,
            bx1:bx2
        ] = 1

        roi_values = cam[
            mask == 1
        ]

        if roi_values.size == 0:

            raise RuntimeError(
                "No valid activation region."
            )

        # Suppress weak activation.

        threshold = np.percentile(
            roi_values,
            65
        )

        localized_cam = np.zeros_like(
            cam
        )

        localized_cam[
            mask == 1
        ] = cam[
            mask == 1
        ]

        localized_cam[
            localized_cam < threshold
        ] = 0

        maximum = localized_cam.max()

        if maximum > 0:

            localized_cam = (
                localized_cam / maximum
            )

        # -----------------------------------------
        # HEATMAP
        # -----------------------------------------

        heatmap = cv2.applyColorMap(
            np.uint8(
                255 * localized_cam
            ),
            cv2.COLORMAP_JET
        )

        heatmap = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )

        # -----------------------------------------
        # OVERLAY
        # -----------------------------------------

        overlay = image_rgb.copy()

        roi_heatmap = heatmap[
            by1:by2,
            bx1:bx2
        ]

        roi_original = image_rgb[
            by1:by2,
            bx1:bx2
        ]

        roi_cam = localized_cam[
            by1:by2,
            bx1:bx2
        ]

        alpha = (
            roi_cam * 0.65
        )[..., None]

        blended = (
            roi_original * (1 - alpha)
            +
            roi_heatmap * alpha
        )

        overlay[
            by1:by2,
            bx1:bx2
        ] = np.uint8(
            np.clip(
                blended,
                0,
                255
            )
        )

        cv2.rectangle(
            overlay,
            (bx1, by1),
            (bx2, by2),
            (0, 255, 0),
            2
        )

        return (
            Image.fromarray(heatmap),
            Image.fromarray(overlay),
            float(score.detach().item()),
            match_iou
        )

    finally:

        for handle in handles:
            handle.remove()

        detector.zero_grad(
            set_to_none=True
        )


# =========================================================
# 6. XAI EXPLANATION GENERATOR
# =========================================================

def generate_explanation(
    object_name,
    confidence,
    match_iou
):

    explanation = f"""
    The YOLO11n model classified this region as
    **{object_name}** with a detection confidence of
    **{confidence:.2%}**.

    Grad-CAM highlights image regions whose feature
    activations contributed most strongly to the selected
    class-score prediction.

    The visualization is restricted to the detected
    bounding box so that the highlighted evidence can
    be inspected locally.
    """

    if match_iou < 0.10:

        explanation += """

        **Caution:** The internal prediction-to-box match
        is weak. This visualization may not accurately
        explain the displayed detection.
        """

    return explanation


# =========================================================
# 7. APPLICATION HEADER
# =========================================================

st.markdown(
    '<div class="main-title">'
    'Explainable AI-Based Mobile Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'THz Object Detection | YOLO11n | Grad-CAM Explainability'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Upload a genuine THz image for analysis. "
    "Ordinary RGB images cannot be converted into genuine "
    "THz measurements using this application."
)


# =========================================================
# 8. LOAD MODEL
# =========================================================

try:

    model = load_model()

    st.success(
        "Trained YOLO11n model loaded successfully."
    )

except Exception as error:

    st.error(
        f"Could not load trained model: {error}"
    )

    st.stop()


# =========================================================
# 9. SIDEBAR SETTINGS
# =========================================================

st.sidebar.title("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.90,
    value=0.25,
    step=0.05
)

st.sidebar.markdown("---")

st.sidebar.write("**Model:** YOLO11n")
st.sidebar.write("**Image Size:** 416 × 416")
st.sidebar.write("**XAI:** Grad-CAM")
st.sidebar.write("**Target Class:** Cell Phone (CP)")

st.sidebar.markdown("---")

st.sidebar.caption(
    "The confidence score is a model score, "
    "not a calibrated probability."
)


# =========================================================
# 10. IMAGE UPLOAD
# =========================================================

st.markdown(
    '<div class="section-heading">Upload THz Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a THz image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "bmp"
    ]
)


# =========================================================
# 11. IMAGE ANALYSIS
# =========================================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    image_rgb = np.array(image)

    st.image(
        image,
        caption="Uploaded THz Image",
        width=400
    )

    if st.button(
        "Analyse THz Image",
        type="primary",
        use_container_width=True
    ):

        # -----------------------------------------
        # YOLO DETECTION
        # -----------------------------------------

        with st.spinner(
            "Detecting objects using YOLO11n..."
        ):

            results = model.predict(
                source=image_rgb,
                imgsz=IMG_SIZE,
                conf=confidence,
                iou=0.7,
                rect=False,
                verbose=False
            )

        result = results[0]

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(
                    box.cls.item()
                )

                score = float(
                    box.conf.item()
                )

                class_name = CLASS_NAMES.get(
                    class_id,
                    model.names[class_id]
                )

                xyxy = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .tolist()
                )

                detections.append({

                    "Object": class_name,

                    "Confidence": score,

                    "Class ID": class_id,

                    "Box": xyxy
                })

        # -----------------------------------------
        # DASHBOARD METRICS
        # -----------------------------------------

        st.divider()

        st.header("Detection Overview")

        total_objects = len(
            detections
        )

        mobile_count = sum(
            item["Class ID"] == 2
            for item in detections
        )

        other_count = (
            total_objects - mobile_count
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Objects",
            total_objects
        )

        col2.metric(
            "Mobile Phones",
            mobile_count
        )

        col3.metric(
            "Other Objects",
            other_count
        )

        if mobile_count > 0:

            st.success(
                f"{mobile_count} mobile phone "
                "detection(s) found."
            )

        else:

            st.warning(
                "No mobile phone detected above "
                "the selected confidence threshold."
            )

        # -----------------------------------------
        # DETECTION IMAGE
        # -----------------------------------------

        st.divider()

        st.header("Detection Results")

        annotated = result.plot()

        annotated = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Original THz Image",
                use_container_width=True
            )

        with col2:

            st.image(
                annotated,
                caption="YOLO11n Detection",
                use_container_width=True
            )

        # -----------------------------------------
        # DETECTION TABLE
        # -----------------------------------------

        st.divider()

        st.subheader("Detected Objects")

        if detections:

            st.dataframe(
                [
                    {
                        "Object": item["Object"],

                        "Confidence": (
                            f"{item['Confidence']:.2%}"
                        ),

                        "Class ID": item["Class ID"]
                    }

                    for item in detections
                ],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No objects detected."
            )

        # -----------------------------------------
        # INDIVIDUAL XAI ANALYSIS
        # -----------------------------------------

        st.divider()

        st.header(
            "Explainable AI - Individual Object Analysis"
        )

        if detections:

            st.write(
                "Each detected object is analysed separately. "
                "Its Grad-CAM heatmap is restricted to its "
                "corresponding bounding box."
            )

            for index, detection in enumerate(
                detections
            ):

                object_name = detection["Object"]

                class_id = detection["Class ID"]

                score = detection["Confidence"]

                box = detection["Box"]

                with st.expander(
                    f"Detection {index + 1} | "
                    f"{object_name} | {score:.2%}",
                    expanded=(index == 0)
                ):

                    st.subheader(
                        f"Detection {index + 1}: {object_name}"
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Detection Confidence",
                        f"{score:.2%}"
                    )

                    col2.metric(
                        "Class ID",
                        class_id
                    )

                    st.write(
                        "**Bounding Box Coordinates:**"
                    )

                    st.code(
                        f"x1: {box[0]:.2f}\n"
                        f"y1: {box[1]:.2f}\n"
                        f"x2: {box[2]:.2f}\n"
                        f"y2: {box[3]:.2f}"
                    )

                    # Generate individual Grad-CAM.

                    try:

                        with st.spinner(
                            f"Generating Grad-CAM for {object_name}..."
                        ):

                            (
                                heatmap,
                                overlay,
                                raw_score,
                                match_iou
                            ) = generate_gradcam(
                                model,
                                image_rgb,
                                class_id,
                                box
                            )

                        # ---------------------------------
                        # XAI VISUALIZATION
                        # ---------------------------------

                        st.markdown(
                            "### Explainable AI Visualization"
                        )

                        cam1, cam2 = st.columns(2)

                        with cam1:

                            st.image(
                                heatmap,
                                caption="Localized Grad-CAM Heatmap",
                                use_container_width=True
                            )

                        with cam2:

                            st.image(
                                overlay,
                                caption="Grad-CAM Overlay",
                                use_container_width=True
                            )

                        # ---------------------------------
                        # EXPLANATION
                        # ---------------------------------

                        st.markdown(
                            "### Why was this object detected?"
                        )

                        explanation = generate_explanation(
                            object_name,
                            score,
                            match_iou
                        )

                        st.markdown(
                            f'<div class="explanation-card">'
                            f'{explanation}'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                        st.metric(
                            "Internal Prediction-to-Box IoU",
                            f"{match_iou:.3f}"
                        )

                        if match_iou < 0.10:

                            st.warning(
                                "Weak internal prediction matching. "
                                "This heatmap should not be treated "
                                "as a reliable explanation of this "
                                "specific detection."
                            )

                        st.caption(
                            "Grad-CAM is an interpretability aid. "
                            "It shows regions associated with the "
                            "selected model score, not definitive "
                            "proof of object identity or causation."
                        )

                    except Exception as error:

                        st.error(
                            f"Grad-CAM error: {error}"
                        )

                        st.info(
                            "YOLO detection is still available. "
                            "Only the explanation generation failed."
                        )

        else:

            st.info(
                "No detections are available for XAI analysis."
            )

        # -----------------------------------------
        # FINAL DISCLAIMER
        # -----------------------------------------

        st.divider()

        st.caption(
            "Research prototype | YOLO11n | THz Concealed "
            "Object Detection | Grad-CAM Explainability. "
            "Predictions depend on dataset coverage and "
            "model performance."
        )
