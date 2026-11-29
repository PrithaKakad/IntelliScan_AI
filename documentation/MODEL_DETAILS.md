# IntelliScan AI - Model Details

## 1. Visible Mobile Detection
- Framework: Ultralytics YOLO
- Checkpoint: models/major_project/best_model.pt
- Task: Object Detection
- Number of classes: 1
- Class ID 0: mobile

Alternative checkpoint:
- models/major_project/visible_results_last.pt

## 2. Concealed Mobile Detection
- Framework: Ultralytics YOLO
- Checkpoint: models/major_project/concealed_best_gpu.pt
- Task: Object Detection
- Number of classes: 1
- Class ID 0: concealed_phone

Alternative checkpoints:
- concealed_best_cpu.pt
- concealed_last_cpu.pt
- concealed_last_gpu.pt

## 3. THz Object Detection
- Framework: Ultralytics YOLO
- Checkpoint: models/thz_project/thz_best.pt
- Task: Object Detection
- Number of classes: 11

| Class ID | Dataset Label | Display Name |
|---|---|---|
| 0 | CK | CK |
| 1 | CL | Cigarette Lighter |
| 2 | CP | Cell Phone |
| 3 | GA | GA |
| 4 | KC | KC |
| 5 | KK | KK |
| 6 | LW | Leather Wallet |
| 7 | MD | MD |
| 8 | SS | SS |
| 9 | UNKNOWN | Unknown Object |
| 10 | WB | Water Bottle |

Unverified abbreviations are intentionally retained without guessing their meanings.

## Model Loading Implementation
File: modules/common/model_manager.py

Responsibilities:
- Maintain checkpoint paths.
- Load models using Ultralytics YOLO.
- Reuse loaded model instances.
- Select CUDA when available, otherwise CPU.
- Provide class-name mappings.
- Support unloading models.

## Model Verification
All three checkpoints were successfully loaded and inspected.
All three were confirmed as object detection models.
