
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM


class YOLOOutputWrapper(torch.nn.Module):
    """Expose the YOLO model output in a form CAM can process."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)

        if isinstance(output, tuple):
            output = output[0]

        return output


class YOLOv8CAM:
    def __init__(self, model_path):
        self.device = torch.device("cpu")

        self.yolo = YOLO(str(model_path))
        self.yolo.model.to(self.device)
        self.yolo.model.eval()

        self.model = YOLOOutputWrapper(self.yolo.model)
        self.model.eval()

        # Use a late feature layer for EigenCAM.
        self.target_layer = self.yolo.model.model[-2]

        self.cam = EigenCAM(
            model=self.model,
            target_layers=[self.target_layer]
        )

    @staticmethod
    def _letterbox(image, size=640):
        """Resize without distorting the original image aspect ratio."""

        height, width = image.shape[:2]

        scale = min(size / width, size / height)

        new_width = int(round(width * scale))
        new_height = int(round(height * scale))

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )

        canvas = np.full((size, size, 3), 114, dtype=np.uint8)

        left = (size - new_width) // 2
        top = (size - new_height) // 2

        canvas[
            top:top + new_height,
            left:left + new_width
        ] = resized

        return canvas, scale, left, top, new_width, new_height

    @staticmethod
    def _normalize_inside_box(cam_map, x1, y1, x2, y2):
        """Normalize CAM only inside the detected region."""

        roi = cam_map[y1:y2, x1:x2]

        if roi.size == 0:
            return np.zeros_like(cam_map, dtype=np.float32)

        roi = roi.astype(np.float32)

        low = float(np.min(roi))
        high = float(np.max(roi))

        normalized = np.zeros_like(cam_map, dtype=np.float32)

        if high - low < 1e-8:
            return normalized

        normalized_roi = (roi - low) / (high - low)

        # Suppress weak activation noise inside the detection box.
        threshold = np.percentile(normalized_roi, 60)
        normalized_roi[normalized_roi < threshold] = 0

        max_value = float(np.max(normalized_roi))

        if max_value > 1e-8:
            normalized_roi /= max_value

        normalized[y1:y2, x1:x2] = normalized_roi

        return normalized

    def generate_heatmap(
        self,
        image,
        detected_box=None,
        confidence=None
    ):
        """
        Generate a localized EigenCAM heatmap.

        detected_box must use original-image pixel coordinates:
        (x1, y1, x2, y2).

        If no box is supplied, a fallback YOLO detection is performed.
        """

        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        original = image.copy()
        height, width = original.shape[:2]

        # Use the actual detection box supplied by the application.
        if detected_box is None:
            results = self.yolo.predict(
                source=original,
                conf=0.25,
                device="cpu",
                verbose=False
            )

            if not results or results[0].boxes is None:
                return original, None

            boxes = results[0].boxes

            if len(boxes) == 0:
                return original, None

            best_index = int(
                torch.argmax(boxes.conf).item()
            )

            detected_box = (
                boxes.xyxy[best_index]
                .detach()
                .cpu()
                .numpy()
            )

            confidence = float(
                boxes.conf[best_index].item()
            )

        x1, y1, x2, y2 = map(float, detected_box)

        # Clip coordinates to image boundaries.
        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, 0, width))
        y2 = int(np.clip(y2, 0, height))

        if x2 <= x1 or y2 <= y1:
            return original, confidence

        # Preserve aspect ratio during CAM preprocessing.
        letterboxed, scale, left, top, new_width, new_height = (
            self._letterbox(original)
        )

        rgb = cv2.cvtColor(
            letterboxed,
            cv2.COLOR_BGR2RGB
        )

        input_tensor = torch.from_numpy(
            rgb.transpose(2, 0, 1).copy()
        ).float().unsqueeze(0) / 255.0

        input_tensor = input_tensor.to(self.device)

        # EigenCAM is class-agnostic. The bounding-box mask below
        # localizes its visualization to the supplied detection.
        grayscale_cam = self.cam(
            input_tensor=input_tensor,
            targets=None
        )[0]

        cam_map = cv2.resize(
            grayscale_cam,
            (640, 640),
            interpolation=cv2.INTER_LINEAR
        )

        # Remove letterbox padding and restore original dimensions.
        cam_content = cam_map[
            top:top + new_height,
            left:left + new_width
        ]

        cam_original = cv2.resize(
            cam_content,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        # Normalize and retain activation only inside the detection box.
        localized_cam = self._normalize_inside_box(
            cam_original,
            x1, y1, x2, y2
        )

        heatmap = cv2.applyColorMap(
            np.uint8(localized_cam * 255),
            cv2.COLORMAP_JET
        )

        # Blend heatmap only where meaningful activation exists.
        overlay = original.copy()

        active_mask = localized_cam > 0

        blended = cv2.addWeighted(
            original,
            0.55,
            heatmap,
            0.45,
            0
        )

        overlay[active_mask] = blended[active_mask]

        # Draw the exact detection box used for this explanation.
        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = "Mobile"

        if confidence is not None:
            label += f" {float(confidence):.2f}"

        label_y = max(y1 - 10, 20)

        cv2.putText(
            overlay,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        return overlay, confidence
