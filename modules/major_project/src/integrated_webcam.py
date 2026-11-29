"""
Live visible + concealed (pocket bulge) phone detection with heatmaps.

Efficiency changes vs. the original version:
  1. ONE forward pass per model per frame. The original ran YOLO predict() and then
     ran the whole network AGAIN inside EigenCAM. Here a forward hook captures the
     feature map during predict(), and EigenCAM is computed from that same pass.
  2. No pytorch_grad_cam dependency. EigenCAM (first principal component of the
     activations) is computed directly on the GPU with a tiny CxC eigen-decomposition.
  3. FP16 inference on CUDA.
  4. Webcam is read in a background thread, so inference never waits on the camera
     and always sees the latest frame (no stale-buffer lag).
  5. Heatmap is colorized and blended only inside each bounding box (small ROI).
  6. Heatmap is skipped when nothing is detected (no wasted work).
"""

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

VISIBLE_MODEL = ROOT / "models" / "best.pt"
CONCEALED_MODEL = (
    ROOT / "runs" / "concealed_training_gpu"
    / "yolov8n_30ep" / "weights" / "best.pt"
)

IMAGE_SIZE = 640
VISIBLE_CONF = 0.50
CONCEALED_CONF = 0.40      # bulges are subtler -> slightly lower threshold; tune it
HEATMAP_LEVEL = 1          # 0 = P3 (fine, stride 8), 1 = P4 (balanced), 2 = P5 (coarse)
USE_HALF = True
CAM_INDEX = 0

GREEN = (0, 255, 0)
PURPLE = (255, 0, 255)


# --------------------------------------------------------------------------- #
# Threaded webcam reader
# --------------------------------------------------------------------------- #
class WebcamStream:
    def __init__(self, index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ok, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.running = self.ok
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ok, self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# --------------------------------------------------------------------------- #
# Detector with built-in EigenCAM (single forward pass)
# --------------------------------------------------------------------------- #
class PhoneDetector:
    def __init__(self, weights, label, color, conf, device):
        self.label = label
        self.color = color
        self.conf = conf
        self.device = device
        self.half = USE_HALF and device.type == "cuda"

        self.model = YOLO(str(weights))
        self.net = self.model.model.to(device).eval()

        self._act = None          # feature map captured by hook
        self._input_shape = None  # (H, W) of the letterboxed network input

        # Warm-up so ultralytics finishes fusing/half-casting the network
        # BEFORE we attach hooks.
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self._predict(dummy)

        detect_head = self.net.model[-1]
        layer_idx = detect_head.f[min(HEATMAP_LEVEL, len(detect_head.f) - 1)]
        self.net.model[layer_idx].register_forward_hook(self._save_activation)
        self.net.register_forward_pre_hook(self._save_input_shape)
        print(f"[{label}] classes={self.model.names} | heatmap layer={layer_idx}")

    # hooks ------------------------------------------------------------------
    def _save_activation(self, module, inputs, output):
        self._act = output

    def _save_input_shape(self, module, args):
        if args and torch.is_tensor(args[0]):
            self._input_shape = tuple(args[0].shape[-2:])

    # inference ---------------------------------------------------------------
    def _predict(self, frame):
        with torch.inference_mode():
            return self.model.predict(
                source=frame,
                conf=self.conf,
                imgsz=IMAGE_SIZE,
                device=self.device.index or 0,
                half=self.half,
                verbose=False,
            )[0]

    def detect(self, frame):
        """Returns (boxes_xyxy int Nx4, confidences N)."""
        result = self._predict(frame)
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 4), dtype=int), np.empty(0)
        return (
            boxes.xyxy.cpu().numpy().astype(int),
            boxes.conf.cpu().numpy(),
        )

    # EigenCAM ------------------------------------------------------------------
    @torch.inference_mode()
    def heatmap(self, frame_shape):
        """EigenCAM from the activation captured during detect(). Returns HxW float [0,1]."""
        if self._act is None or self._input_shape is None:
            return None

        act = self._act[0].float()               # (C, h, w)
        c, h, w = act.shape
        flat = act.reshape(c, -1)                # (C, hw)
        centered = flat - flat.mean(dim=1, keepdim=True)

        # Top principal direction in channel space via small CxC eigh.
        cov = centered @ centered.T
        _, vecs = torch.linalg.eigh(cov)
        proj = vecs[:, -1] @ centered            # (hw,)

        # Eigenvector sign is arbitrary: orient it to correlate with activation energy.
        if (proj * flat.norm(dim=0)).sum() < 0:
            proj = -proj

        cam = torch.relu(proj).reshape(h, w).cpu().numpy()

        # Undo letterbox: upsample to network input, crop padding, resize to frame.
        in_h, in_w = self._input_shape
        fh, fw = frame_shape[:2]
        r = min(in_h / fh, in_w / fw)
        new_h, new_w = int(round(fh * r)), int(round(fw * r))
        top = max(0, (in_h - new_h) // 2)
        left = max(0, (in_w - new_w) // 2)

        cam = cv2.resize(cam, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        cam = cam[top:top + new_h, left:left + new_w]
        cam = cv2.resize(cam, (fw, fh), interpolation=cv2.INTER_LINEAR)
        return cam

    # drawing -------------------------------------------------------------------
    def draw(self, canvas, boxes, confs, cam):
        fh, fw = canvas.shape[:2]
        for (x1, y1, x2, y2), conf in zip(boxes, confs):
            x1, x2 = np.clip([x1, x2], 0, fw)
            y1, y2 = np.clip([y1, y2], 0, fh)
            if x2 <= x1 or y2 <= y1:
                continue

            if cam is not None:
                roi_cam = cam[y1:y2, x1:x2]
                lo, hi = roi_cam.min(), roi_cam.max()
                if hi > lo:
                    norm = ((roi_cam - lo) / (hi - lo) * 255).astype(np.uint8)
                    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
                    roi = canvas[y1:y2, x1:x2]
                    cv2.addWeighted(roi, 0.55, heat, 0.45, 0, dst=roi)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), self.color, 2)
            cv2.putText(
                canvas, f"{self.label} {conf:.2f}", (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, self.color, 2,
            )


# --------------------------------------------------------------------------- #
def main():
    for p in (VISIBLE_MODEL, CONCEALED_MODEL):
        if not p.is_file():
            raise FileNotFoundError(f"Model not found: {p}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate your .venv-gpu environment.")

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0))

    visible = PhoneDetector(VISIBLE_MODEL, "Visible phone", GREEN, VISIBLE_CONF, device)
    concealed = PhoneDetector(CONCEALED_MODEL, "Concealed phone (bulge)", PURPLE, CONCEALED_CONF, device)

    cam_stream = WebcamStream(CAM_INDEX).start()
    if not cam_stream.ok:
        print("ERROR: Could not open webcam.")
        return

    show_heatmap = True
    fps, prev = 0.0, time.perf_counter()
    print("Running. Q = quit | H = toggle heatmaps")

    try:
        while True:
            ok, frame = cam_stream.read()
            if not ok:
                print("ERROR: Could not read webcam frame.")
                break

            output = frame.copy()

            v_boxes, v_conf = visible.detect(frame)
            c_boxes, c_conf = concealed.detect(frame)

            v_found, c_found = len(v_boxes) > 0, len(c_boxes) > 0

            v_cam = visible.heatmap(frame.shape) if (v_found and show_heatmap) else None
            c_cam = concealed.heatmap(frame.shape) if (c_found and show_heatmap) else None

            if v_found:
                visible.draw(output, v_boxes, v_conf, v_cam)
            if c_found:
                concealed.draw(output, c_boxes, c_conf, c_cam)

            if v_found and c_found:
                status = "VISIBLE + CONCEALED PHONE DETECTED"
            elif v_found:
                status = "VISIBLE PHONE DETECTED"
            elif c_found:
                status = "CONCEALED PHONE DETECTED"
            else:
                status = "NO PHONE DETECTED"
            status_color = (0, 0, 255) if (v_found or c_found) else GREEN

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            cv2.rectangle(output, (10, 10), (output.shape[1] - 10, 55), (30, 30, 30), -1)
            cv2.putText(output, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, status_color, 2)
            cv2.putText(output, f"{fps:.1f} FPS", (output.shape[1] - 110, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(output, "Green: visible | Purple: concealed | H: heatmap | Q: quit",
                        (12, output.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.47,
                        (255, 255, 255), 1)

            cv2.imshow("Visible + Concealed Phone Detection", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                show_heatmap = not show_heatmap

    except torch.cuda.OutOfMemoryError:
        print("GPU memory exhausted. Use a smaller IMAGE_SIZE or disable heatmaps.")
    finally:
        cam_stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()