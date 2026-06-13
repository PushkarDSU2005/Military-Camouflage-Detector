# AI-Powered Camouflage Detection & Surveillance System

## Description and Details
A production-grade, end-to-end AI platform engineered for detecting hidden military personnel, camouflaged targets, and distant individuals in highly complex and obscured environments. By leveraging state-of-the-art computer vision models like YOLOv8m-seg for instance segmentation, ByteTrack for persistent object tracking, and Real-ESRGAN for super-resolution, this system provides unprecedented accuracy and real-time situational awareness. 

It is designed to be hardware-accelerated for low latency, making it suitable for live drone feeds, CCTV, and edge device deployments. The integrated web dashboard serves as a Command Center for real-time video analytics and event logging.

## Workflow
1. **Data Acquisition**: Video streams are captured via RTSP, Webcams, or pre-recorded video files.
2. **Preprocessing & Enhancement**: If the feed is of low resolution or the targets are distant, the Real-ESRGAN module upscales the frames in real-time.
3. **Detection & Segmentation**: The enhanced frames are passed through a custom-trained YOLOv8m-seg model. It detects camouflaged individuals and generates precise pixel-level masks.
4. **Tracking**: ByteTrack assigns and maintains unique IDs for each detected target across frames, ensuring continuous tracking even under temporary occlusion.
5. **Analytics & Dashboarding**: The Flask backend processes the tracking data, logs events, and serves a live MJPEG stream with overlays to the intuitive web dashboard.

## Project Architecture

| Component | Description | Input | Output |
| :--- | :--- | :--- | :--- |
| **Video Source** | Captures input video stream | Webcams, RTSP, Video Files | Raw Video Frames |
| **Real-ESRGAN** | Optional module for super-resolution and enhancement | Low-res / Distant Frames | Upscaled High-res Frames |
| **YOLOv8m-seg** | Performs instance segmentation to detect camouflaged targets | Enhanced or Raw Frames | Pixel-level Masks, Bounding Boxes |
| **ByteTrack** | Tracks detected objects persistently across frames | Detections & Masks | Tracked Entities with Unique IDs |
| **JSON Logger** | Records tracking and event data | Tracked Entities | System Logs |
| **Flask Backend** | API and stream processing server | Tracked Video Feed | MJPEG Stream & REST Endpoints |
| **Web Dashboard** | Frontend command center for system monitoring | REST APIs & Stream | User Interface (Analytics & Video) |

## Project Structure

```text
camouflage_detection_system/
├── dashboard/                 # Flask web server and UI components
├── dataset/                   # Unified and merged datasets (train, val, test)
├── inference/                 # Scripts for running detections and exporting models
├── preprocessing/             # Scripts for augmenting and merging datasets
├── super_resolution/          # Real-ESRGAN upscaling components
├── training/                  # YOLOv8m-seg training configurations and scripts
├── pre_train_audit.py         # Script to audit data before training
└── README.md                  # Project documentation
```

## Features

- **High Accuracy Segmentation**: Custom trained YOLOv8 medium segmentation model optimized with Focal Loss and Hard Example Mining for camouflaged targets.
- **Super Resolution**: Integrated Real-ESRGAN upscaling for distant or low-quality drone feeds.
- **Persistent Tracking**: ByteTrack assigns persistent IDs to detected threats.
- **Real-Time Dashboard**: Flask-based "Command Center" dashboard with live analytics, system health monitoring, and event logs.
- **Hardware Acceleration**: Support for ONNX and TensorRT (FP16) optimizations for < 200ms latency.

## Setup Instructions

### 1. Environment Preparation

Ensure you have Python 3.9+ and CUDA installed (if using NVIDIA GPU).

```bash
git clone <this-repository>
cd camouflage_detection_system
pip install -r requirements.txt
# Requirements: ultralytics, opencv-python, flask, psutil, albumentations, realesrgan, basicsr
```

### 2. Dataset Processing

If you need to merge the 4 source datasets into the unified YOLO format:

```bash
python preprocessing/dataset_merger.py
```

This will automatically deduplicate, verify, and split the data into `dataset/train`, `dataset/val`, and `dataset/test`.

### 3. Training the Model

To train the YOLOv8m-seg model from scratch with the customized hyperparameters:

```bash
python training/train.py
```
*Note: Ensure TensorBoard or Weights & Biases is active to monitor metrics.*

## How to Run This Project

To run the dashboard, follow these exact two steps:

**Step 1:** Change to the project directory
```bash
cd "c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system"
```

**Step 2:** Run the Flask application using the virtual environment
```bash
..\.venv\Scripts\python.exe dashboard\app.py
```

Open `http://localhost:5000` in your web browser.

## Deployment Guides

### Local / RTX GPU
Run natively using PyTorch CUDA. The PyTorch `.pt` model weights are loaded automatically by `detector.py`. 

### Edge (Jetson Nano / Xavier / Orin)
1. Run the export script on the target device (or equivalent architecture):
```bash
python inference/export.py --weights training/runs/camouflage_yolov8m_seg/weights/best.pt
```
2. This generates a `.engine` TensorRT file.
3. Update `dashboard/app.py` to point the `weights_path` to `best.engine`.

## API Documentation

The backend exposes several REST endpoints:

- `GET /video_feed`: Streams multipart MJPEG with bounding boxes/masks.
- `GET /api/stats`: Returns JSON containing `{fps, total_detections, cpu_usage, ram_usage}`.
- `POST /api/set_source`: Changes the input feed. Payload: `{"source": "0"}` or `{"source": "rtsp://..."}`.
- `POST /api/toggle_sr`: Enables or disables Real-ESRGAN. Payload: `{"enable_sr": true}`.
