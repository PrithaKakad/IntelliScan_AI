
from ultralytics import YOLO

def main():
    model = YOLO(
        r"C:\Users\hp\Downloads\MajorProject2\runs\concealed_training_gpu\yolov8n_30ep\weights\best.pt"
    )

    metrics = model.val(
        data=r"C:\Users\hp\Downloads\MajorProject2\dataset\concealed_phone.yolov8\data_gpu.yaml",
        device=0,
        workers=0,
        plots=True
    )

    print("\n===== EVALUATION RESULTS =====")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP@50:     {metrics.box.map50:.4f}")
    print(f"mAP@50-95:  {metrics.box.map:.4f}")

    f1 = metrics.box.f1
    if len(f1):
        print(f"F1-score:   {float(f1.mean()):.4f}")
    else:
        print("F1-score unavailable")

if __name__ == "__main__":
    main()
