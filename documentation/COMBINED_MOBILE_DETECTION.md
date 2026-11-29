# Combined Mobile Detection Module

## 1. Overview

IntelliScan AI integrates two independently trained YOLO models into a unified mobile detection module.

The system detects:
- Visible Mobile Phones
- Concealed Mobile Phones

Both models analyse the same input image or live camera frame. Their predictions are combined into one annotated result.

## 2. Model Architecture

The combined detection module uses two separate trained models:

| Model | Detection Class | Purpose |
|---|---|---|
| Visible Mobile Model | mobile | Detects visible mobile phones |
| Concealed Mobile Model | concealed_phone | Detects concealed mobile phones |

The original trained weights are preserved independently.

## 3. Detection Workflow

1. Receive an uploaded image or webcam frame.
2. Convert the input into RGB format.
3. Pass the image to the visible mobile detection model.
4. Pass the same image to the concealed mobile detection model.
5. Collect predictions from both models.
6. Combine the detections into a single result.
7. Draw bounding boxes and confidence scores.
8. Display separate visible and concealed detection counts.
9. Generate model-specific XAI explanations when enabled.
10. Display and save the annotated output.

## 4. System Architecture

```mermaid
flowchart TD
    A[Input Source] --> B[Image Upload / Live Camera]
    B --> C[Image Preprocessing]
    C --> D[Combined Mobile Detection Module]

    D --> E[Visible Mobile YOLO Model]
    D --> F[Concealed Mobile YOLO Model]

    E --> G[Visible Predictions]
    F --> H[Concealed Predictions]

    G --> I[Combined Detection Results]
    H --> I

    I --> J[Bounding Boxes and Confidence Scores]
    J --> K[Detection Counts and Results]

    I --> L[Model-Specific XAI]
    L --> M[EigenCAM Explanations]

    K --> N[Streamlit User Interface]
    M --> N

    N --> O[Display / Capture / Download]
```

## 5. Bounding Box Visualization

The application uses separate colours to distinguish the two detection categories:

- Green: Visible Mobile
- Orange: Concealed Mobile

Each detection displays its class label and confidence percentage.

## 6. Explainable Artificial Intelligence

XAI is generated using the model corresponding to each detection.

- Visible mobile detections use the visible mobile model.
- Concealed mobile detections use the concealed mobile model.

The explanation module generates activation heatmaps to help visualize image regions contributing to the model's prediction.

## 7. Live Camera Integration

The live camera module uses Streamlit WebRTC to receive webcam frames.

For every processed frame:
1. Both mobile detection models are executed.
2. Their results are combined.
3. The annotated frame is returned to the webcam display.
4. The latest frame can be captured and saved.
5. XAI can be generated for the captured frame.

## 8. Output Metrics

The interface displays:
- Total detected mobiles
- Visible mobile count
- Concealed mobile count
- Combined inference time
- Individual detection confidence
- Bounding box coordinates

## 9. Software Components

| Component | Responsibility |
|---|---|
| app.py | Streamlit interface and application navigation |
| modules/common/mobile_detector.py | Executes and combines both mobile models |
| modules/common/live_camera.py | Processes real-time webcam frames |
| modules/common/detector.py | Executes individual YOLO predictions |
| modules/common/model_manager.py | Loads and manages trained model weights |
| modules/common/xai_explainer.py | Generates model-specific XAI explanations |

## 10. THz Module Independence

The THz object detection module remains independent of the combined mobile detection module.

It uses its own trained model, dataset, class configuration and simulation workflow.

## 11. Important Implementation Note

The visible and concealed models are not merged into a single neural network and are not retrained together.

They are independently executed on the same input, and their predictions are combined at the application level.

Inference is sequential in the current implementation. The combined inference time represents the sum of the two model inference times.

## 12. Conclusion

The combined mobile detection module provides a unified interface for detecting visible and concealed mobile phones through image uploads and live camera input. It preserves the original trained models and supports separate detection reporting and model-specific explainability.
