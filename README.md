# YOLOv8-Based UAV Object Detection and Tracking

## Project Description

This project was developed for the Artificial Intelligence Methods Project 2 course. It performs object detection and object tracking on UAV-related video or live camera input using a trained YOLOv8 model.

The project is a course prototype focused on computer vision inference, visualization, logging, and basic experimental metrics.

## Features

- YOLOv8 object detection
- Object tracking with ByteTrack / fallback tracker
- Video file processing
- Live camera/webcam processing
- Optional preprocessing with CLAHE and resize
- Output video generation
- CSV detection logging
- JSON summary metrics

## Project Structure

```text
ai_methods_p2/
|-- models/
|   `-- best.pt
|-- data/
|   `-- test_video.mp4
|-- src/
|-- outputs/
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Installation

Windows commands:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Required Files

- Place the trained model at `models/best.pt`.
- Place the test video at `data/test_video.mp4` if using video mode.

The trained model file is not included in the public repository.

## Configuration

Main settings are located in `src/config.py`.

- `INPUT_SOURCE`: use `"video"` or `"camera"`
- `VIDEO_PATH`: path to the input video file
- `CAMERA_INDEX`: webcam/camera device index
- `CONF_THRESHOLD`: YOLO confidence threshold
- `IMG_SIZE`: YOLO inference image size
- `USE_CLAHE`: enable or disable CLAHE preprocessing
- `TRACKING_ENABLED`: enable or disable object tracking
- `SHOW_WINDOW`: show the processed frames in an OpenCV window
- `SAVE_OUTPUT_VIDEO`: save the processed video to disk

## Running with Video Input

Set in `src/config.py`:

```python
INPUT_SOURCE = "video"
```

Run:

```bat
python src/main.py
```

## Running with Camera Input

Set in `src/config.py`:

```python
INPUT_SOURCE = "camera"
CAMERA_INDEX = 0
```

Run:

```bat
python src/main.py
```

Press `q` to quit safely while the display window is active.

## Outputs

- `outputs/result_video.mp4`
- `outputs/detections.csv`
- `outputs/summary.json`

## Metrics

`summary.json` contains:

- `total_frames`
- `processed_frames`
- `frames_with_detection`
- `detection_rate`
- `average_confidence`
- `average_fps`
- `total_tracks`
- `average_detections_per_frame`

## Notes

- The trained model file is not included in the public repository.
- Large videos, model weights, and output files are ignored by `.gitignore`.
- This project does not include drone control, PID control, flight commands, Jetson deployment, or Teknofest-specific rules.
- It is a course project prototype for object detection and tracking.
