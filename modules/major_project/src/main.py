"""
Explainable AI Concealed Mobile Detection System
------------------------------------------------
Detects visible phones and possible concealed phones using YOLOv8.
Includes EigenCAM heatmaps and an additional phone-shape validation step.


import argparse
import threading
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WINDOW_NAME = "Explainable AI Concealed Mobile Detection System"
FONT = cv2.FONT_HERSHEY_SIMPLEX

PURPLE = (255, 0, 255)
GREEN = (0, 255, 0)
WARN_COLOR = (0, 165, 255)
ALERT_COLOR = (0, 0, 255)

DEFAULT_CONCEALED = "runs/concealed_training_gpu/yolov8n_30ep/weights/best.pt"
DEFAULT_VISIBLE = "models/best.pt"


def parse_args():
    p = argparse.ArgumentParser(
        description="Explainable concealed-phone webcam demo"
    )

    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--model", type=str, default=DEFAULT_CONCEALED)
    p.add_argument("--visible-model", type=str, default=DEFAULT_VISIBLE)

    p.add_argument("--no-visible", action="store_true")

    p.add_argument("--pocket-pad", type=float, default=0.15)

    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--visible-conf", type=float, default=0.50)

    p.add_argument("--imgsz", type=int, default=640)

    p.add_argument("--heatmap-every", type=int, default=1)

    p.add_argument("--pocket-zone", type=float, default=0.0)

    p.add_argument("--no-heatmap", action="store_true")

    p.add_argument(
        "--heatmap-level",
        type=int,
        default=1,
        choices=[0, 1, 2]
    )

    p.add_argument("--confirm-frames", type=int, default=3)

    # NEW: PHONE SIZE / SHAPE VALIDATION
    p.add_argument(
        "--min-phone-ratio",
        type=float,
        default=1.70,
        help="Minimum phone aspect ratio"
    )

    p.add_argument(
        "--max-phone-ratio",
        type=float,
        default=2.70,
        help="Maximum phone aspect ratio"
    )

    p.add_argument(
        "--disable-size-check",
        action="store_true",
        help="Disable phone shape validation"
    )

    return p.parse_args()


# ---------------------------------------------------------
# WEBCAM STREAM
# ---------------------------------------------------------

class WebcamStream:

    def __init__(self, index=0, width=640, height=480):

        self.cap = cv2.VideoCapture(index)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.ok, self.frame = self.cap.read()

        self.lock = threading.Lock()

        self.running = self.ok

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True
        )

    def start(self):

        self.thread.start()

        return self

    def _loop(self):

        while self.running:

            ok, frame = self.cap.read()

            with self.lock:

                self.ok = ok
                self.frame = frame

    def read(self):

        with self.lock:

            if self.frame is None:
                return False, None

            return self.ok, self.frame.copy()

    def release(self):

        self.running = False

        self.thread.join(timeout=1)

        self.cap.release()


# ---------------------------------------------------------
# YOLO + EIGENCAM DETECTOR
# ---------------------------------------------------------

class XAIDetector:

    def __init__(
        self,
        weights,
        label,
        color,
        conf,
        imgsz,
        device,
        heatmap_level
    ):

        self.label = label
        self.color = color
        self.conf = conf
        self.imgsz = imgsz

        self.device = device

        self.half = device.type == "cuda"

        self.predict_device = (
            device.index or 0
            if device.type == "cuda"
            else "cpu"
        )

        self.model = YOLO(str(weights))

        self.net = self.model.model.to(device).eval()

        self._act = None
        self._input_shape = None

        # Warm-up
        self._predict(
            np.zeros((480, 640, 3), dtype=np.uint8)
        )

        head = self.net.model[-1]

        layer_idx = head.f[
            min(heatmap_level, len(head.f) - 1)
        ]

        self.net.model[layer_idx].register_forward_hook(
            self._save_act
        )

        self.net.register_forward_pre_hook(
            self._save_shape
        )

        print(
            f"[{label}] classes={self.model.names} "
            f"| heatmap layer={layer_idx}"
        )

    def _save_act(self, module, inputs, output):

        self._act = output

    def _save_shape(self, module, args):

        if args and torch.is_tensor(args[0]):

            self._input_shape = tuple(
                args[0].shape[-2:]
            )

    def _predict(self, frame):

        with torch.inference_mode():

            return self.model.predict(
                source=frame,
                conf=self.conf,
                imgsz=self.imgsz,
                device=self.predict_device,
                half=self.half,
                verbose=False
            )[0]

    def detect(self, frame):

        boxes = self._predict(frame).boxes

        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy().astype(int)

        conf = boxes.conf.cpu().numpy()

        return [
            (*b, float(c))
            for b, c in zip(xyxy, conf)
        ]

    @torch.inference_mode()
    def heatmap(self, frame_shape):

        if self._act is None or self._input_shape is None:
            return None

        act = self._act[0].float()

        c, h, w = act.shape

        flat = act.reshape(c, -1)

        centered = flat - flat.mean(
            dim=1,
            keepdim=True
        )

        _, vecs = torch.linalg.eigh(
            centered @ centered.T
        )

        proj = vecs[:, -1] @ centered

        if (proj * flat.norm(dim=0)).sum() < 0:
            proj = -proj

        cam = torch.relu(proj).reshape(
            h, w
        ).cpu().numpy()

        in_h, in_w = self._input_shape

        fh, fw = frame_shape[:2]

        r = min(
            in_h / fh,
            in_w / fw
        )

        new_h = int(round(fh * r))
        new_w = int(round(fw * r))

        top = max(0, (in_h - new_h) // 2)
        left = max(0, (in_w - new_w) // 2)

        cam = cv2.resize(
            cam,
            (in_w, in_h),
            interpolation=cv2.INTER_LINEAR
        )

        cam = cam[
            top:top + new_h,
            left:left + new_w
        ]

        return cv2.resize(
            cam,
            (fw, fh),
            interpolation=cv2.INTER_LINEAR
        )


# ---------------------------------------------------------
# IOU
# ---------------------------------------------------------

def iou(a, b):

    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])

    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    inter = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    union = (
        (a[2] - a[0]) * (a[3] - a[1]) +
        (b[2] - b[0]) * (b[3] - b[1]) -
        inter
    )

    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------
# NEW: PHONE SHAPE VALIDATION
# ---------------------------------------------------------

def phone_shape_is_plausible(
    detection,
    min_ratio=1.70,
    max_ratio=2.70
):
    """
    Checks the bounding-box aspect ratio.

    Approximate standard smartphone dimensions:
    Length: 140-175 mm
    Width: 65-82 mm

    This is NOT a physical millimetre measurement.
    It is only a supporting geometric check.
    """

    x1, y1, x2, y2, _conf = detection

    width = max(1, x2 - x1)

    height = max(1, y2 - y1)

    ratio = max(width, height) / min(width, height)

    return min_ratio <= ratio <= max_ratio


# ---------------------------------------------------------
# DRAW DETECTIONS + HEATMAP
# ---------------------------------------------------------

def draw_detections(
    frame,
    detections,
    cam,
    label,
    color,
    pad=0.0,
    focus=False
):

    fh, fw = frame.shape[:2]

    for i, (
        x1, y1, x2, y2, conf
    ) in enumerate(detections, start=1):

        x1 = int(np.clip(x1, 0, fw))
        x2 = int(np.clip(x2, 0, fw))

        y1 = int(np.clip(y1, 0, fh))
        y2 = int(np.clip(y2, 0, fh))

        if x2 <= x1 or y2 <= y1:
            continue

        if cam is not None:

            px = int((x2 - x1) * pad)
            py = int((y2 - y1) * pad)

            hx1 = max(0, x1 - px)
            hx2 = min(fw, x2 + px)

            hy1 = max(0, y1 - py)
            hy2 = min(fh, y2 + py)

            roi_cam = cam[hy1:hy2, hx1:hx2]

            lo, hi = roi_cam.min(), roi_cam.max()

            if hi > lo:

                norm = (roi_cam - lo) / (hi - lo)

                roi = frame[hy1:hy2, hx1:hx2]

                if focus:

                    gh, gw = norm.shape

                    gy = np.exp(
                        -(np.linspace(-1, 1, gh) ** 2) /
                        (2 * 0.6 ** 2)
                    )

                    gx = np.exp(
                        -(np.linspace(-1, 1, gw) ** 2) /
                        (2 * 0.6 ** 2)
                    )

                    norm = norm * np.outer(gy, gx)

                    norm = norm / max(
                        norm.max(),
                        1e-6
                    )

                    heat = cv2.applyColorMap(
                        (norm * 255).astype(np.uint8),
                        cv2.COLORMAP_JET
                    )

                    alpha = (0.75 * norm)[..., None]

                    roi[:] = (
                        roi * (1 - alpha) +
                        heat * alpha
                    ).astype(np.uint8)

                else:

                    heat = cv2.applyColorMap(
                        (norm * 255).astype(np.uint8),
                        cv2.COLORMAP_JET
                    )

                    cv2.addWeighted(
                        roi,
                        0.55,
                        heat,
                        0.45,
                        0,
                        dst=roi
                    )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            frame,
            f"{label} {i}: {conf * 100:.1f}%",
            (x1, max(y1 - 10, 20)),
            FONT,
            0.6,
            color,
            2
        )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    args = parse_args()

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cpu":

        print(
            "WARNING: CUDA not available, "
            "running on CPU (will be slow)."
        )

    else:

        torch.backends.cudnn.benchmark = True

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Loading models...")

    try:

        concealed = XAIDetector(
            args.model,
            "Concealed phone",
            PURPLE,
            args.conf,
            args.imgsz,
            device,
            args.heatmap_level
        )

        visible = None

        if not args.no_visible:

            visible = XAIDetector(
                args.visible_model,
                "Visible phone",
                GREEN,
                args.visible_conf,
                args.imgsz,
                device,
                args.heatmap_level
            )

    except Exception as e:

        print(
            f"ERROR: Failed to load models: {e}"
        )

        return

    stream = WebcamStream(args.camera).start()

    if not stream.ok:

        print(
            f"ERROR: Could not open webcam "
            f"(index {args.camera})."
        )

        return

    print(
        "Webcam started. Q = quit | H = toggle heatmap"
    )

    show_heatmap = not args.no_heatmap

    frame_count = 0
    streak = 0

    cached = {
        "c": None,
        "v": None
    }

    prev = time.perf_counter()

    fps = 0.0

    try:

        while True:

            ok, frame = stream.read()

            if not ok:

                print(
                    "ERROR: Could not read webcam frame."
                )

                break

            frame_count += 1

            refresh = (
                show_heatmap and
                frame_count % max(args.heatmap_every, 1) == 0
            )

            try:

                c_dets = concealed.detect(frame)

                raw_v_dets = (
                    visible.detect(frame)
                    if visible else []
                )

            except Exception as e:

                print(
                    f"WARNING: Detection failed "
                    f"on this frame: {e}"
                )

                c_dets = []
                raw_v_dets = []

            # -----------------------------------------
            # PHONE SHAPE VALIDATION
            # -----------------------------------------

            rejected_v_dets = []

            if visible and not args.disable_size_check:

                v_dets = []

                for det in raw_v_dets:

                    if phone_shape_is_plausible(
                        det,
                        args.min_phone_ratio,
                        args.max_phone_ratio
                    ):

                        v_dets.append(det)

                    else:

                        rejected_v_dets.append(det)

            else:

                v_dets = raw_v_dets

            # -----------------------------------------
            # POCKET ZONE
            # -----------------------------------------

            if args.pocket_zone > 0:

                zone_y = int(
                    frame.shape[0] * args.pocket_zone
                )

                c_dets = [
                    c for c in c_dets
                    if (c[1] + c[3]) / 2 >= zone_y
                ]

            # -----------------------------------------
            # REMOVE DUPLICATE DETECTIONS
            # -----------------------------------------

            c_dets = [
                c for c in c_dets
                if all(
                    iou(c[:4], v[:4]) < 0.5
                    for v in v_dets
                )
            ]

            # -----------------------------------------
            # HEATMAP
            # -----------------------------------------

            if show_heatmap and c_dets and refresh:

                cached["c"] = concealed.heatmap(
                    frame.shape
                )

            if show_heatmap and v_dets and refresh and visible:

                cached["v"] = visible.heatmap(
                    frame.shape
                )

            output = frame.copy()

            # -----------------------------------------
            # VISIBLE PHONE
            # -----------------------------------------

            if v_dets:

                draw_detections(
                    output,
                    v_dets,
                    cached["v"] if show_heatmap else None,
                    "Visible phone",
                    GREEN
                )

            # -----------------------------------------
            # CONCEALED PHONE
            # -----------------------------------------

            if c_dets:

                draw_detections(
                    output,
                    c_dets,
                    cached["c"] if show_heatmap else None,
                    "Concealed phone (possible)",
                    PURPLE,
                    pad=args.pocket_pad,
                    focus=True
                )

            # -----------------------------------------
            # REJECTED OBJECTS
            # -----------------------------------------

            for (
                x1, y1, x2, y2, conf
            ) in rejected_v_dets:

                x1, y1 = int(x1), int(y1)
                x2, y2 = int(x2), int(y2)

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    WARN_COLOR,
                    2
                )

                cv2.putText(
                    output,
                    (
                        "Object detected - "
                        "not confirmed mobile "
                        f"({conf * 100:.1f}%)"
                    ),
                    (x1, max(y1 - 10, 20)),
                    FONT,
                    0.48,
                    WARN_COLOR,
                    2
                )

            # -----------------------------------------
            # POCKET ZONE DISPLAY
            # -----------------------------------------

            if args.pocket_zone > 0:

                zy = int(
                    output.shape[0] * args.pocket_zone
                )

                cv2.line(
                    output,
                    (0, zy),
                    (output.shape[1], zy),
                    PURPLE,
                    1
                )

                cv2.putText(
                    output,
                    "pocket zone",
                    (output.shape[1] - 130, zy - 6),
                    FONT,
                    0.45,
                    PURPLE,
                    1
                )

            # -----------------------------------------
            # STATUS MESSAGE
            # -----------------------------------------

            streak = (
                streak + 1
                if (c_dets or v_dets)
                else 0
            )

            if streak >= args.confirm_frames and v_dets:

                text = (
                    f"VISIBLE PHONE DETECTED "
                    f"(visible: {len(v_dets)})"
                )

                color = ALERT_COLOR

            elif c_dets:

                text = (
                    "POSSIBLE CONCEALED PHONE - "
                    "VERIFY OBJECT"
                )

                color = WARN_COLOR

            elif v_dets:

                text = "Possible visible phone..."

                color = WARN_COLOR

            elif rejected_v_dets:

                text = (
                    "OBJECT DETECTED - "
                    "NOT CONFIRMED AS MOBILE"
                )

                color = WARN_COLOR

            else:

                text = "No Mobile Detected"

                color = GREEN

            cv2.putText(
                output,
                text,
                (20, 40),
                FONT,
                0.8,
                color,
                2
            )

            # -----------------------------------------
            # FPS
            # -----------------------------------------

            now = time.perf_counter()

            fps = (
                0.9 * fps +
                0.1 * (1.0 / max(now - prev, 1e-6))
            )

            prev = now

            cv2.putText(
                output,
                f"FPS: {fps:.1f}",
                (20, output.shape[0] - 20),
                FONT,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                WINDOW_NAME,
                output
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("h"):
                show_heatmap = not show_heatmap

    finally:

        stream.release()

        cv2.destroyAllWindows()

        print(
            "Webcam released. Exiting."
        )


if __name__ == "__main__":
    main()