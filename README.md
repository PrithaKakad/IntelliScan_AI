\# IntelliScan AI



IntelliScan AI is an AI-powered object detection application combining visible mobile phone detection, concealed mobile phone detection, and Terahertz (THz) object detection.



\## Features



\### 1. Combined Mobile Detection

\- Detects visible and concealed mobile phones simultaneously.

\- Image upload support.

\- Live webcam detection.

\- Bounding boxes and confidence scores.

\- Explainable AI (XAI) visualizations.



\### 2. THz Object Detection

\- THz image upload.

\- YOLO-based object detection.

\- Predicted classes and confidence scores.

\- Bounding box visualization.

\- Explainable AI support.

\- Dataset simulation when test images are available.



\## Technologies Used

\- Python

\- Streamlit

\- PyTorch

\- YOLO

\- OpenCV

\- NumPy

\- Pandas

\- EigenCAM

\- Streamlit-WebRTC



\## Required Model Files

\- `models/major\_project/best\_model.pt` — Visible mobile detection.

\- `models/major\_project/concealed\_best\_gpu.pt` — Concealed mobile detection.

\- `models/thz\_project/thz\_best.pt` — THz object detection.



\## How to Run



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the application:



```bash

streamlit run app.py

```



\## Deployment Notes

\- CPU inference is supported.

\- Webcam functionality depends on browser permissions and WebRTC connectivity.

\- Image upload is available as an alternative.

\- THz dataset simulation requires the original test images.



\## Disclaimer



This project is an academic prototype developed for educational and research purposes. It is not a certified security screening system.

