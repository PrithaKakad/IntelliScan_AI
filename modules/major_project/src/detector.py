from ultralytics import YOLO
from pathlib import Path


class PhoneDetector:

    def __init__(self):
        model_path = Path(__file__).parent.parent / "models" / "best.pt"

        self.model = YOLO(str(model_path))

    def detect(self, frame):

        results = self.model.predict(
            source=frame,
            conf=0.25,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])

                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": confidence
                })

        return detections