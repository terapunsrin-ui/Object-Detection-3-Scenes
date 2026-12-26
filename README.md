# Object Detection (3 Scenes with ROI Filtering)

A Python computer vision CLI/GUI tool built with **YOLO11n (ONNX)** and **OpenCV DNN** to detect objects across 3 indoor scenes (**Classroom**, **Kitchen**, and **Living Room**) with 2-layer filtering (Scene profile + Polygon ROI).

## Features
- Detects objects from static images or real-time webcam streams.
- 2-layer filtering:
  1. **Scene Profile:** Filters detections against expected object sets per room (`>= 5` unique object types target).
  2. **ROI (Region of Interest):** Toggleable polygon ROI with `bottom` / `center` anchor modes and interactive mouse drawing.
- Letterbox resizing to preserve aspect ratio and batched NMS post-processing.
- Tkinter file picker with Windows Thai-path safe image loading/saving (`np.fromfile` / `cv2.imdecode`).
- Saves annotated screenshots and 3-scene summary grids under `scans/`.

## Setup
```bash
pip install opencv-python numpy

