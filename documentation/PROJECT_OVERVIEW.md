# IntelliScan AI
## Project Overview

### Project Description
IntelliScan AI is an integrated AI-based object detection system combining visible mobile phone detection, concealed mobile phone detection, and Terahertz (THz) image-based object detection.

The application uses independently trained YOLO models for the three detection tasks.

### Main Modules
1. Visible Mobile Detection
2. Concealed Mobile Detection
3. THz Object Detection
4. Explainable AI (XAI) - planned integration
5. Integrated Streamlit User Interface - planned integration

### Project Objectives
- Detect visible mobile phones in images and webcam streams.
- Detect concealed mobile phones using the trained concealed-phone model.
- Identify objects from the THz image dataset.
- Display bounding boxes, predicted classes, and confidence scores.
- Provide visual explanations using XAI.
- Maintain separate detection pipelines within one application.

### Development Environment
- Operating System: Windows
- Programming Language: Python
- Deep Learning Framework: PyTorch
- Object Detection Framework: Ultralytics YOLO
- Interface Framework: Streamlit (planned integrated interface)
- Image Processing: OpenCV
- Explainability Library: grad-cam
- GPU: NVIDIA GeForce GTX 1650
- Python Environment: Python 3.12

### Important Design Decision
The three trained models remain independent. Their class labels and prediction outputs must not be mixed.

The original source projects are preserved separately. IntelliScan AI is developed in a new project directory.
