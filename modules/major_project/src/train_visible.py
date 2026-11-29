from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="dataset/mobile_detection.yolov8/data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    project="results",
    name="visible_phone_yolov8n"
)