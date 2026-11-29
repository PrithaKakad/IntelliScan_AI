from ultralytics import YOLO

model = YOLO(
    r"runs\detect\results\visible_phone_yolov8n-3\weights\best.pt"
)

model.predict(
    source=r"evaluation\visible_phone",
    conf=0.15,
    save=True,
    project="results",
    name="partial_test_low_conf"
)