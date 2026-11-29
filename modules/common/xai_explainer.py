
import cv2
import numpy as np
import torch

from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from modules.common.model_manager import model_manager


class YOLOFeatureWrapper(torch.nn.Module):
    """Expose an intermediate YOLO feature tensor to EigenCAM."""

    def __init__(self, yolo_model, target_layer):
        super().__init__()
        self.yolo_model = yolo_model
        self.target_layer = target_layer
        self.features = None

        self.hook = target_layer.register_forward_hook(
            self._save_features
        )

    def _save_features(self, module, inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]

        self.features = output

    def forward(self, x):
        self.features = None
        self.yolo_model(x)

        if self.features is None:
            raise RuntimeError("YOLO feature extraction failed.")

        return self.features

    def close(self):
        self.hook.remove()


class XAIExplainer:
    """Generate EigenCAM visualizations focused on detected objects."""

    INPUT_SIZE = 640

    def __init__(self):
        self.manager = model_manager

    @staticmethod
    def _get_target_layer(model):
        layers = model.model.model

        if len(layers) < 2:
            raise RuntimeError("YOLO feature layers not found.")

        return layers[-2]

    def _prepare_input(self, image_rgb):
        """
        Resize and pad the image to a square 640x640 tensor.
        Preserve scale and padding for mapping CAM to original image.
        """

        height, width = image_rgb.shape[:2]
        size = self.INPUT_SIZE

        scale = min(size / width, size / height)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        resized = cv2.resize(
            image_rgb,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR,
        )

        pad_x = (size - new_width) // 2
        pad_y = (size - new_height) // 2

        canvas = np.full(
            (size, size, 3),
            114,
            dtype=np.uint8,
        )

        canvas[
            pad_y:pad_y + new_height,
            pad_x:pad_x + new_width,
        ] = resized

        tensor = torch.from_numpy(
            canvas.transpose(2, 0, 1).copy()
        ).float().unsqueeze(0) / 255.0

        return tensor, {
            "width": width,
            "height": height,
            "new_width": new_width,
            "new_height": new_height,
            "pad_x": pad_x,
            "pad_y": pad_y,
        }

    @staticmethod
    def _restore_cam(cam, geometry):
        """Remove letterbox padding and restore original dimensions."""

        x = geometry["pad_x"]
        y = geometry["pad_y"]
        w = geometry["new_width"]
        h = geometry["new_height"]

        cropped = cam[y:y + h, x:x + w]

        restored = cv2.resize(
            cropped,
            (geometry["width"], geometry["height"]),
            interpolation=cv2.INTER_LINEAR,
        )

        return restored.astype(np.float32)

    @staticmethod
    def _crop_to_detection(cam, bbox, image_shape):
        """Restrict the displayed activation map to the detected box."""

        height, width = image_shape[:2]

        x1 = max(0, min(width, int(bbox["x1"])))
        y1 = max(0, min(height, int(bbox["y1"])))
        x2 = max(0, min(width, int(bbox["x2"])))
        y2 = max(0, min(height, int(bbox["y2"])))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid detection bounding box.")

        mask = np.zeros((height, width), dtype=np.float32)
        mask[y1:y2, x1:x2] = 1.0

        focused = cam.astype(np.float32) * mask

        region = focused[y1:y2, x1:x2]

        if region.size and region.max() > region.min():
            region = (
                (region - region.min())
                / (region.max() - region.min() + 1e-8)
            )

            focused[y1:y2, x1:x2] = region

        return focused

    @staticmethod
    def _generate_explanation(detection, mode):
        class_name = detection["class_name"]
        confidence = detection["confidence_percent"]

        descriptions = {
            "visible": (
                "The visible-mobile detector identified visual patterns "
                "consistent with its trained mobile class."
            ),
            "concealed": (
                "The concealed-mobile detector identified visual patterns "
                "consistent with its trained concealed-phone class."
            ),
            "thz": (
                f"The THz detector classified the region as {class_name} "
                "using learned THz image features."
            ),
        }

        return (
            f"{descriptions[mode]} "
            f"Confidence: {confidence:.2f}%."
        )

    def explain_detection(self, image_rgb, detection, mode="visible"):

        if mode not in {"visible", "concealed", "thz"}:
            raise ValueError("Unsupported detection mode.")

        if not isinstance(image_rgb, np.ndarray):
            raise TypeError("Expected an RGB NumPy image.")

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image.")

        image_rgb = np.ascontiguousarray(image_rgb)
        image_float = image_rgb.astype(np.float32) / 255.0

        model = self.manager.load_model(mode)
        yolo_model = model.model

        target_layer = self._get_target_layer(model)

        device = next(yolo_model.parameters()).device

        input_tensor, geometry = self._prepare_input(image_rgb)
        input_tensor = input_tensor.to(device)

        wrapper = YOLOFeatureWrapper(
            yolo_model,
            target_layer,
        ).to(device)

        cam = None

        try:
            cam = EigenCAM(
                model=wrapper,
                target_layers=[target_layer],
            )

            with torch.enable_grad():
                grayscale_cam = cam(
                    input_tensor=input_tensor,
                    targets=None,
                )

            raw_cam = grayscale_cam[0]

            restored_cam = self._restore_cam(
                raw_cam,
                geometry,
            )

            focused_cam = self._crop_to_detection(
                restored_cam,
                detection["bbox"],
                image_rgb.shape,
            )

            heatmap_rgb = show_cam_on_image(
                image_float,
                focused_cam,
                use_rgb=True,
            )

            return {
                "heatmap": heatmap_rgb,
                "activation_map": focused_cam,
                "explanation": self._generate_explanation(
                    detection,
                    mode,
                ),
                "bounding_box": detection["bbox"],
                "class_name": detection["class_name"],
                "confidence": detection["confidence_percent"],
            }

        finally:
            if cam is not None:
                cam.activations_and_grads.release()

            wrapper.close()

            del wrapper

    def explain_all(self, image_rgb, detections, mode="visible"):

        explanations = []

        for index, detection in enumerate(detections):

            try:
                result = self.explain_detection(
                    image_rgb,
                    detection,
                    mode,
                )

                result["detection_index"] = index
                explanations.append(result)

            except Exception as error:
                explanations.append({
                    "detection_index": index,
                    "class_name": detection["class_name"],
                    "confidence": detection["confidence_percent"],
                    "bounding_box": detection["bbox"],
                    "heatmap": None,
                    "activation_map": None,
                    "explanation": (
                        f"XAI generation failed: "
                        f"{type(error).__name__}: {error}"
                    ),
                    "error": str(error),
                })

        return explanations


xai_explainer = XAIExplainer()
