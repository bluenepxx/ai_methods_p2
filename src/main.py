"""Run YOLOv8 object detection and tracking on video or camera input."""

from __future__ import annotations

import csv
import sys
import time

import config
from metrics import MetricsCollector
from tracker import ObjectTracker
from utils import CSV_COLUMNS, build_csv_rows, ensure_parent_dir, resolve_path, write_csv_header


def main() -> int:
    input_source = config.INPUT_SOURCE.strip().lower()
    output_video_path = resolve_path(config.OUTPUT_VIDEO_PATH)
    output_csv_path = resolve_path(config.OUTPUT_CSV_PATH)
    output_summary_path = resolve_path(config.OUTPUT_SUMMARY_PATH)
    model_path = resolve_path(config.MODEL_PATH)
    video_path = resolve_path(config.VIDEO_PATH)

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        print(f"Model not found: {config.MODEL_PATH}")
        return 1

    if input_source not in {"video", "camera"}:
        print('Invalid INPUT_SOURCE. Use "video" or "camera".')
        return 1

    if input_source == "video" and not video_path.exists():
        print(f"Video file not found: {config.VIDEO_PATH}")
        return 1

    import cv2
    from detector import YOLODetector
    from preprocessing import preprocess_frame
    from visualizer import draw_results

    capture = open_input_source(cv2, input_source, video_path)
    if capture is None:
        return 1

    total_frames, source_fps, width, height = get_source_properties(cv2, capture, input_source)

    detector = YOLODetector(model_path)
    fallback_tracker = ObjectTracker()
    metrics = MetricsCollector(total_frames=total_frames)
    use_ultralytics_track = config.TRACKING_ENABLED and config.TRACKER_TYPE.lower() == "bytetrack"
    tracking_fallback_reported = False

    writer = None
    if config.SAVE_OUTPUT_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, source_fps, (width, height))
        if not writer.isOpened():
            release_resources(cv2, capture, writer, None)
            print(f"Could not create output video: {config.OUTPUT_VIDEO_PATH}")
            return 1

    csv_file = None
    csv_writer = None
    if config.WRITE_CSV:
        ensure_parent_dir(output_csv_path)
        csv_file = output_csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        write_csv_header(csv_writer)

    frame_no = 0
    stream_start_time = time.perf_counter()

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                break

            frame_no += 1
            if config.MAX_FRAMES is not None and frame_no > config.MAX_FRAMES:
                break

            start_time = time.perf_counter()
            processed_frame = preprocess_frame(frame)

            if use_ultralytics_track:
                try:
                    detections = detector.track(processed_frame, config.TRACKER_TYPE)
                except Exception as exc:
                    use_ultralytics_track = False
                    if not tracking_fallback_reported:
                        print(f"Tracking fallback enabled: {exc}")
                        tracking_fallback_reported = True
                    detections = fallback_tracker.update(detector.detect(processed_frame))
            elif config.TRACKING_ENABLED:
                detections = fallback_tracker.update(detector.detect(processed_frame))
            else:
                detections = detector.detect(processed_frame)

            elapsed = max(time.perf_counter() - start_time, 1e-9)
            current_fps = 1.0 / elapsed
            metrics.update(detections, current_fps)

            visualized_frame = draw_results(processed_frame, detections, current_fps)
            if visualized_frame.shape[1] != width or visualized_frame.shape[0] != height:
                visualized_frame = cv2.resize(visualized_frame, (width, height))

            if csv_writer is not None:
                time_sec = get_frame_time(frame_no, source_fps, input_source, stream_start_time)
                for row in build_csv_rows(frame_no, time_sec, detections, current_fps):
                    csv_writer.writerow(row)

            if writer is not None:
                writer.write(visualized_frame)

            if config.SHOW_WINDOW:
                cv2.imshow(config.PROJECT_NAME, visualized_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if frame_no % 30 == 0:
                avg_conf = _average_confidence(detections)
                track_count = len(
                    {detection.get("track_id") for detection in detections if detection.get("track_id") is not None}
                )
                print(
                    f"frame={frame_no}, source={input_source}, detections={len(detections)}, "
                    f"tracks={track_count}, fps={current_fps:.1f}, avg_conf={avg_conf:.2f}"
                )

    finally:
        release_resources(cv2, capture, writer, csv_file)

    if config.WRITE_SUMMARY:
        metrics.write_summary(output_summary_path)

    summary = metrics.summary()
    print("Processing completed.")
    print(f"Output video: {config.OUTPUT_VIDEO_PATH}")
    print(f"CSV log: {config.OUTPUT_CSV_PATH}")
    print(f"Summary: {config.OUTPUT_SUMMARY_PATH}")
    print(
        "Summary metrics: "
        f"processed_frames={summary['processed_frames']}, "
        f"detection_rate={summary['detection_rate']:.3f}, "
        f"average_confidence={summary['average_confidence']:.3f}, "
        f"average_fps={summary['average_fps']:.2f}, "
        f"total_tracks={summary['total_tracks']}"
    )
    return 0


def open_input_source(cv2, input_source: str, video_path):
    """Open video file or camera according to config.py."""
    if input_source == "video":
        if not video_path.exists():
            print(f"Video file not found: {config.VIDEO_PATH}")
            return None

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            print(f"Could not open video file: {config.VIDEO_PATH}")
            return None
        return capture

    capture = cv2.VideoCapture(config.CAMERA_INDEX)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)

    if not capture.isOpened():
        capture.release()
        print("Camera could not be opened. Check CAMERA_INDEX.")
        return None

    return capture


def get_source_properties(cv2, capture, input_source: str) -> tuple[int, float, int, int]:
    """Read frame count, FPS and frame size from the active source."""
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if input_source == "video" else 0
    source_fps = capture.get(cv2.CAP_PROP_FPS) or config.CAMERA_FPS
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.CAMERA_WIDTH
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.CAMERA_HEIGHT

    return total_frames, float(source_fps), width, height


def get_frame_time(frame_no: int, source_fps: float, input_source: str, stream_start_time: float) -> float:
    """Calculate frame time in seconds for CSV logging."""
    if input_source == "camera":
        return time.perf_counter() - stream_start_time

    return frame_no / source_fps


def release_resources(cv2, capture, writer, csv_file) -> None:
    """Release OpenCV and file resources safely."""
    if capture is not None:
        capture.release()
    if writer is not None:
        writer.release()
    if csv_file is not None:
        csv_file.close()
    cv2.destroyAllWindows()


def _average_confidence(detections) -> float:
    if not detections:
        return 0.0
    return sum(float(detection.get("confidence", 0.0)) for detection in detections) / len(detections)


if __name__ == "__main__":
    sys.exit(main())
