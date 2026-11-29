from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from modules.common.model_manager import model_manager


class DetectionEngine:
    """Common image detection engine for IntelliScan AI."""

    VALID_MODES = {"visible", "concealed", "thz"}

    def __init__(self):
        self.manager = model_manager

    @staticmethod
    def _prepare_image(image):
        """
        Convert uploaded images to the format expected by YOLO.
        PIL images and NumPy arrays are assumed to use RGB ordering.
        File paths can also be supplied directly.
        """
        if isinstance(image, (str, Path)):
            path = Path(image)

            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")

            return str(path)

        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Input image is empty.")

            if image.ndim == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

            if image.ndim == 3 and image.shape[2] == 3:
                return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            raise ValueError("Unsupported NumPy image dimensions.")

        raise TypeError(
            "Image must be a file path, PIL image, or RGB NumPy array."
        )

    def detect(
        self,
        image,
        mode="visible",
        confidence=0.25,
        iou=0.45,
        image_size=640,
    ):
        """
        Perform detection and return structured results.

        Returns:
            mode
            detections
            counts
            total_detections
            annotated_image
            original_image
            inference_time_ms
        """
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid detection mode: {mode}. "
                f"Choose from {sorted(self.VALID_MODES)}."
            )

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        if not 0 < iou <= 1:
            raise ValueError("IoU must be greater than 0 and at most 1.")

        prepared = self._prepare_image(image)

        result = self.manager.predict(
            mode=mode,
            image=prepared,
            confidence=confidence,
            iou=iou,
            image_size=image_size,
        )

        if result is None:
            raise RuntimeError("The detector returned no result.")

        detections = []
        counts = Counter()

        boxes = result.boxes

        if boxes is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            scores = boxes.conf.cpu().numpy()

            for coordinates, class_id, score in zip(
                xyxy, classes, scores
            ):
                class_name = self.manager.get_class_name(
                    mode, class_id
                )

                x1, y1, x2, y2 = [
                    int(round(value)) for value in coordinates
                ]

                detection = {
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "confidence": float(score),
                    "confidence_percent": round(float(score) * 100, 2),
                    "bbox": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    },
                }

                detections.append(detection)
                counts[class_name] += 1

        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(
            annotated_bgr, cv2.COLOR_BGR2RGB
        )

        original_bgr = result.orig_img
        original_rgb = cv2.cvtColor(
            original_bgr, cv2.COLOR_BGR2RGB
        )

        inference_time = result.speed.get("inference", 0.0)

        return {
            "mode": mode,
            "detections": detections,
            "counts": dict(counts),
            "total_detections": len(detections),
            "annotated_image": annotated_rgb,
            "original_image": original_rgb,
            "inference_time_ms": round(float(inference_time), 2),
            "image_width": int(result.orig_shape[1]),
            "image_height": int(result.orig_shape[0]),
        }


detection_engine = DetectionEngine()
