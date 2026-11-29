
import threading

import cv2
from av import VideoFrame
from streamlit_webrtc import VideoProcessorBase

from modules.common.mobile_detector import mobile_detection_engine


class MobileCameraProcessor(VideoProcessorBase):
    """Processes webcam frames using both mobile detection models."""

    def __init__(
        self,
        mode="combined",
        confidence=0.25,
        iou=0.45,
        image_size=640,
    ):
        self.mode = mode
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size

        self.lock = threading.Lock()

        self.latest_original = None
        self.latest_annotated = None
        self.latest_detections = []
        self.latest_counts = {}
        self.latest_inference_ms = 0.0
        self.latest_error = None

    def recv(self, frame):
        frame_bgr = frame.to_ndarray(format="bgr24")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        try:
            result = mobile_detection_engine.detect(
                image=frame_rgb,
                confidence=self.confidence,
                iou=self.iou,
                image_size=self.image_size,
            )

            annotated_rgb = result["annotated_image"]

            with self.lock:
                self.latest_original = frame_rgb.copy()
                self.latest_annotated = annotated_rgb.copy()
                self.latest_detections = result["detections"]
                self.latest_counts = result["counts"]
                self.latest_inference_ms = result["inference_time_ms"]
                self.latest_error = None

            output_bgr = cv2.cvtColor(
                annotated_rgb,
                cv2.COLOR_RGB2BGR,
            )

        except Exception as error:
            output_bgr = frame_bgr

            with self.lock:
                self.latest_error = (
                    f"{type(error).__name__}: {error}"
                )

        return VideoFrame.from_ndarray(
            output_bgr,
            format="bgr24",
        )

    def get_latest_result(self):
        with self.lock:
            if self.latest_annotated is None:
                return None

            return {
                "original_image": self.latest_original.copy(),
                "annotated_image": self.latest_annotated.copy(),
                "detections": list(self.latest_detections),
                "counts": dict(self.latest_counts),
                "total_detections": len(self.latest_detections),
                "inference_time_ms": self.latest_inference_ms,
                "error": self.latest_error,
            }
