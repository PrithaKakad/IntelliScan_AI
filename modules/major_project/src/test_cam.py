import cv2
from cam_explainer import YOLOv8CAM


model = YOLOv8CAM("models/best.pt")

image = cv2.imread(
    "dataset/mobile_detection.yolov8/test/images/img_99183_jpg.rf.55def60f90c02ac8f02971a6d79c8619.jpg"
)

result, confidence = model.generate_heatmap(image)

if confidence is None:
    print("No mobile detected.")
else:
    print(f"Mobile detected with confidence: {confidence:.3f}")

    cv2.imwrite(
        "outputs/outputs_heatmaps_test.jpg",
        result
    )

    print("Saved: outputs/heatmaps_test.jpg")