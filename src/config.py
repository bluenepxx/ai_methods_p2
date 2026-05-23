"""Project configuration values."""

PROJECT_NAME = "ai_methods_p2"

MODEL_PATH = "models/best.pt"
INPUT_SOURCE = "camera"  # options: "video", "camera"
VIDEO_PATH = "data/test_video.mp4"
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

OUTPUT_VIDEO_PATH = "outputs/result_video.mp4"
OUTPUT_CSV_PATH = "outputs/detections.csv"
OUTPUT_SUMMARY_PATH = "outputs/summary.json"

DEVICE = "cpu"
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

USE_CLAHE = False
USE_RESIZE = False
RESIZE_WIDTH = 640

TRACKING_ENABLED = True
TRACKER_TYPE = "bytetrack"

SHOW_WINDOW = True
SAVE_OUTPUT_VIDEO = True
WRITE_CSV = True
WRITE_SUMMARY = True

MAX_FRAMES = None

VISUALIZE_CONFIDENCE = True
VISUALIZE_TRACK_ID = True
VISUALIZE_FPS = True
