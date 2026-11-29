
import cv2
import numpy as np

from modules.common.detector import detection_engine


class CombinedMobileDetector:
    """Runs visible and concealed mobile detectors on the same image."""

    MODEL_MODES = ("visible", "concealed")

    COLORS = {
        "visible": (0, 220, 0),
        "concealed": (255, 140, 0),
    }

    DISPLAY_NAMES = {
        "visible": "Visible Mobile",
        "concealed": "Concealed Mobile",
    }

    def detect(
        self,
        image,
        confidence=0.25,
        iou=0.45,
        image_size=640,
    ):
        if isinstance(image, np.ndarray):
            original = image.copy()
        else:
            original = np.asarray(image.convert("RGB"))

        if original.ndim != 3 or original.shape[2] != 3:
            raise ValueError("Expected an RGB image with three channels.")

        all_detections = []
        total_inference_ms = 0.0

        for model_mode in self.MODEL_MODES:
            result = detection_engine.detect(
                image=original,
                mode=model_mode,
                confidence=confidence,
                iou=iou,
                image_size=image_size,
            )

            total_inference_ms += result["inference_time_ms"]

            for detection in result["detections"]:
                item = dict(detection)
                item["model_mode"] = model_mode
                item["class_name"] = self.DISPLAY_NAMES[model_mode]
                all_detections.append(item)

        annotated = original.copy()
        counts = {
            "Visible Mobile": 0,
            "Concealed Mobile": 0,
        }

        for detection in all_detections:
            model_mode = detection["model_mode"]
            label = self.DISPLAY_NAMES[model_mode]
            color = self.COLORS[model_mode]
            bbox = detection["bbox"]

            x1 = int(bbox["x1"])
            y1 = int(bbox["y1"])
            x2 = int(bbox["x2"])
            y2 = int(bbox["y2"])

            confidence_percent = float(
                detection["confidence_percent"]
            )

            counts[label] += 1

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            text = f"{label}: {confidence_percent:.1f}%"

            text_y = max(22, y1 - 8)
            cv2.putText(
                annotated,
                text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return {
            "original_image": original,
            "annotated_image": annotated,
            "detections": all_detections,
            "counts": {
                name: count
                for name, count in counts.items()
                if count > 0
            },
            "total_detections": len(all_detections),
            "inference_time_ms": total_inference_ms,
            "image_width": original.shape[1],
            "image_height": original.shape[0],
        }


mobile_detection_engine = CombinedMobileDetector()
