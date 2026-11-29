# IntelliScan AI - Testing and Results

## Test Record 001: Model Loading

Result: PASSED

All three trained checkpoints loaded successfully using Ultralytics YOLO.

Visible:
- Classes: {0: mobile}

Concealed:
- Classes: {0: concealed_phone}

THz:
- 11 classes, IDs 0 through 10.

Device reported:
- CUDA device 0
- NVIDIA GeForce GTX 1650

## Test Record 002: Detection Engine - Initial Image Tests

Test date: 30 November 2026
Confidence threshold: 0.25
Image size: 640

### Visible Mobile
Sample:
image103_png_jpg.rf.b7a503f465927739432b9b6b1d59bac5.jpg

- Result: 1 detection
- Class: mobile
- Confidence: 77.93%
- Bounding box: (294, 83, 434, 205)
- Image dimensions: 640 x 480
- Reported inference time: 68.29 ms
- Execution: PASSED

### Concealed Mobile
Sample:
WhatsApp Image 2026-09-28 at 7-31-49 PM (1)_jpeg.rf.vxDinHBgYUenrBLm5WBE.jpeg

- Result: 0 detections
- Image dimensions: 1201 x 1600
- Reported inference time: 60.18 ms
- Execution: PASSED
- Detection outcome: Requires further investigation.

### THz
Sample:
D_N_F1_KC_F_RA_CP_F_LA_back_0907141031.jpg

- Result: 0 detections
- Image dimensions: 335 x 880
- Reported inference time: 31.15 ms
- Execution: PASSED
- Detection outcome: Requires further investigation.

## Interpretation
A successful execution means the inference pipeline completed without an exception. It does not prove that the model correctly detected every expected object.

Zero detections in the first concealed and THz samples must be investigated using annotations, additional images, and confidence-threshold comparisons.

The three inference times are individual sample measurements, not a formal benchmark.

## Pending Tests
- Multiple-image evaluation for each model.
- Ground-truth annotation comparison.
- Precision, recall, and mAP evaluation.
- XAI heatmap validation.
- Webcam testing.
- Integrated application testing.
