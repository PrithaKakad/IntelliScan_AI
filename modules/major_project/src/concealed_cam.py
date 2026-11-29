
import cv2
import numpy as np
import torch

from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM


class YOLOOutputWrapper(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):

        output = self.model(x)

        if isinstance(output, tuple):
            output = output[0]

        return output


class ConcealedYOLOCAM:

    def __init__(self, model_path):

        self.yolo = YOLO(model_path)

        # CPU only
        self.yolo.model = self.yolo.model.cpu()

        self.model = YOLOOutputWrapper(
            self.yolo.model
        ).cpu()

        # Same target layer approach as visible XAI
        self.target_layer = self.yolo.model.model[-2]

        self.cam = EigenCAM(
            model=self.model,
            target_layers=[self.target_layer]
        )


    def generate_heatmap(
        self,
        image,
        detected_box=None,
        confidence=None
    ):

        # -------------------------------------------------
        # IF NO BOX IS PROVIDED, DETECT ONE
        # -------------------------------------------------

        if detected_box is None:

            results = self.yolo.predict(
                source=image,
                conf=0.35,
                device="cpu",
                verbose=False
            )

            result = results[0]

            if (
                result.boxes is None
                or len(result.boxes) == 0
            ):
                return image, None

            confidences = (
                result.boxes.conf
                .cpu()
                .numpy()
            )

            best_index = int(
                np.argmax(confidences)
            )

            detected_box = (
                result.boxes.xyxy[
                    best_index
                ]
                .cpu()
                .numpy()
            )

            confidence = float(
                confidences[best_index]
            )


        # -------------------------------------------------
        # BOUNDING BOX
        # -------------------------------------------------

        x1, y1, x2, y2 = map(
            int,
            detected_box
        )

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(
            image.shape[1],
            x2
        )

        y2 = min(
            image.shape[0],
            y2
        )

        if x2 <= x1 or y2 <= y1:

            return image, confidence


        # -------------------------------------------------
        # PREPARE IMAGE
        # -------------------------------------------------

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        resized = cv2.resize(
            rgb,
            (640, 640)
        )

        tensor = torch.from_numpy(
            resized
        ).float()

        tensor = tensor.permute(
            2,
            0,
            1
        )

        tensor = tensor.unsqueeze(0)

        tensor = tensor / 255.0

        tensor = tensor.cpu()


        # -------------------------------------------------
        # EIGENCAM
        # -------------------------------------------------

        grayscale_cam = self.cam(
            input_tensor=tensor,
            targets=None
        )[0]


        # -------------------------------------------------
        # RESIZE CAM
        # -------------------------------------------------

        grayscale_cam = cv2.resize(
            grayscale_cam,
            (
                image.shape[1],
                image.shape[0]
            )
        )


        # -------------------------------------------------
        # NORMALIZE
        # -------------------------------------------------

        grayscale_cam = np.maximum(
            grayscale_cam,
            0
        )

        maximum = grayscale_cam.max()

        if maximum > 0:

            grayscale_cam = (
                grayscale_cam / maximum
            )


        # -------------------------------------------------
        # MASK OUTSIDE DETECTION
        # -------------------------------------------------

        mask = np.zeros_like(
            grayscale_cam
        )

        mask[
            y1:y2,
            x1:x2
        ] = 1.0

        localized_cam = (
            grayscale_cam * mask
        )


        # -------------------------------------------------
        # CREATE HEATMAP
        # -------------------------------------------------

        heatmap = np.uint8(
            255 * localized_cam
        )

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )


        # -------------------------------------------------
        # OVERLAY ONLY INSIDE BOX
        # -------------------------------------------------

        overlay = image.copy()

        roi = overlay[
            y1:y2,
            x1:x2
        ]

        roi_heatmap = heatmap[
            y1:y2,
            x1:x2
        ]

        if roi.size > 0:

            overlay[
                y1:y2,
                x1:x2
            ] = cv2.addWeighted(
                roi,
                0.55,
                roi_heatmap,
                0.45,
                0
            )


        # -------------------------------------------------
        # DRAW BOX
        # -------------------------------------------------

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # -------------------------------------------------
        # LABEL
        # -------------------------------------------------

        if confidence is not None:

            label = (
                f"Concealed Phone "
                f"{confidence:.2f}"
            )

        else:

            label = "Concealed Phone"


        cv2.putText(
            overlay,
            label,
            (
                x1,
                max(y1 - 10, 20)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


        return overlay, confidence
