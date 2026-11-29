# IntelliScan AI - System Architecture

## High-Level Processing Architecture

Input Image / Dataset Image / Webcam
                 |
                 v
       Integrated User Interface
                 |
                 v
          Detection Mode
                 |
       +---------+---------+
       |         |         |
       v         v         v
    Visible   Concealed    THz
     Model      Model     Model
       |         |         |
       v         v         v
    YOLOv8    YOLOv8     YOLO11
       |         |         |
       +---------+---------+
                 |
                 v
        Detection Processing
                 |
                 v
      Bounding Boxes and Scores
                 |
                 v
       Explainable AI Module
          (integration pending)
                 |
                 v
       Results and Visualization

## Implemented Components

1. Model Manager
   File: modules/common/model_manager.py

2. Detection Engine
   File: modules/common/detector.py

3. Dataset Configurations
   Directory: configs/

## Planned Components
- XAI heatmap generation.
- Detection-region-focused explanations.
- Explanation text associated with detections.
- Streamlit interface.
- Webcam processing for mobile detection.
- Sequential THz dataset simulation.

## Design Principle
Each detection mode uses its own trained checkpoint and class definitions. The shared processing layer provides a consistent interface without merging model identities.
