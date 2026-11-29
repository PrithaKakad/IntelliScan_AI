# IntelliScan AI - Dataset Details

## Visible Mobile Dataset
Location:
datasets/major_project/visible_phone.yolov8

Splits:
- train/images
- valid/images
- test/images

Configuration:
configs/major_visible.yaml

Class:
- 0: mobile

## Concealed Mobile Dataset
Location:
datasets/major_project/concealed_phone.yolov8

Splits:
- train/images
- valid/images
- test/images

Configuration:
configs/major_concealed.yaml

Class:
- 0: concealed_phone

## THz Dataset
Location:
datasets/thz_project/split

Splits:
- images/train
- images/val
- images/test

Configuration:
configs/thz_data.yaml

Number of classes: 11

## Configuration Validation
All nine directory checks passed:
- Visible: train, validation, test.
- Concealed: train, validation, test.
- THz: train, validation, test.

The integrated configuration paths point to D:/IntelliScan_AI.
