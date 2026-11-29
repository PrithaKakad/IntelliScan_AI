from pathlib import Path
from threading import RLock

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATHS = {
    "visible": PROJECT_ROOT / "models" / "major_project" / "best_model.pt",
    "concealed": PROJECT_ROOT / "models" / "major_project" / "concealed_best_gpu.pt",
    "thz": PROJECT_ROOT / "models" / "thz_project" / "thz_best.pt",
}

DISPLAY_NAMES = {
    "visible": "Visible Mobile Detection",
    "concealed": "Concealed Mobile Detection",
    "thz": "THz Object Detection",
}

THZ_DISPLAY_NAMES = {
    "CK": "CK",
    "CL": "Cigarette Lighter",
    "CP": "Cell Phone",
    "GA": "GA",
    "KC": "KC",
    "KK": "KK",
    "LW": "Leather Wallet",
    "MD": "MD",
    "SS": "SS",
    "UNKNOWN": "Unknown Object",
    "WB": "Water Bottle",
}


class ModelManager:
    """Loads and manages the three independent IntelliScan AI models."""

    def __init__(self):
        self._models = {}
        self._lock = RLock()
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def available_models(self):
        """Return model availability and file information."""
        return {
            name: {
                "path": str(path),
                "exists": path.is_file(),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2)
                if path.is_file() else None,
            }
            for name, path in MODEL_PATHS.items()
        }

    def load_model(self, mode):
        """Load a model once and reuse it for subsequent predictions."""
        if mode not in MODEL_PATHS:
            raise ValueError(
                f"Unknown model mode: {mode}. "
                f"Available modes: {list(MODEL_PATHS)}"
            )

        with self._lock:
            if mode in self._models:
                return self._models[mode]

            model_path = MODEL_PATHS[mode]

            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Model checkpoint not found: {model_path}"
                )

            model = YOLO(str(model_path))
            self._models[mode] = model

            return model

    def predict(
        self,
        mode,
        image,
        confidence=0.25,
        iou=0.45,
        image_size=640,
    ):
        """Run object detection using the selected independent model."""
        model = self.load_model(mode)

        results = model.predict(
            source=image,
            conf=confidence,
            iou=iou,
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )

        if not results:
            return None

        return results[0]

    def get_class_name(self, mode, class_id):
        """Return the appropriate class label for the selected detector."""
        model = self.load_model(mode)
        raw_name = model.names.get(int(class_id), str(class_id))

        if mode == "thz":
            return THZ_DISPLAY_NAMES.get(raw_name, raw_name)

        return raw_name

    def loaded_models(self):
        """List models currently loaded in memory."""
        return list(self._models.keys())

    def unload_model(self, mode):
        """Release one model from memory."""
        with self._lock:
            if mode in self._models:
                del self._models[mode]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def unload_all(self):
        """Release all loaded models."""
        with self._lock:
            self._models.clear()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


model_manager = ModelManager()
