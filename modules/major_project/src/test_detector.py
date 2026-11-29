import cv2
from detector import PhoneDetector


detector = PhoneDetector()

image_path = r"C:\Users\asus\Downloads\MajorProject2\evaluation\visible_phone\WhatsApp Image 2026-09-02 at 6.15.23 PM.jpeg"

frame = cv2.imread(image_path)

if frame is None:
    print("ERROR: Image could not be loaded.")
    exit()

detections = detector.detect(frame)

print("Number of detections:", len(detections))

for detection in detections:
    print(detection)