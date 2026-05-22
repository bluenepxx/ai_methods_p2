"""Metric collection for video inference experiments."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


class MetricsCollector:

    def __init__(self, total_frames: int = 0) -> None:
        self.total_frames = int(total_frames)
        self.processed_frames = 0
        self.frames_with_detection = 0
        self.confidences: list[float] = []
        self.fps_values: list[float] = []
        self.detections_per_frame: list[int] = []
        self.track_ids: set[int] = set()

    def update(self, detections: list[dict[str, Any]], fps: float) -> None:
        self.processed_frames += 1
        detection_count = len(detections)
        self.detections_per_frame.append(detection_count)
        self.fps_values.append(float(fps))

        if detection_count > 0:
            self.frames_with_detection += 1

        for detection in detections:
            confidence = detection.get("confidence")
            if confidence is not None:
                self.confidences.append(float(confidence))

            track_id = detection.get("track_id")
            if track_id is not None:
                self.track_ids.add(int(track_id))

    def summary(self) -> dict[str, Any]:
        detection_rate = (
            self.frames_with_detection / self.processed_frames if self.processed_frames else 0.0
        )

        return {
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "frames_with_detection": self.frames_with_detection,
            "detection_rate": detection_rate,
            "average_confidence": mean(self.confidences) if self.confidences else 0.0,
            "max_confidence": max(self.confidences) if self.confidences else 0.0,
            "min_confidence": min(self.confidences) if self.confidences else 0.0,
            "average_fps": mean(self.fps_values) if self.fps_values else 0.0,
            "total_tracks": len(self.track_ids),
            "average_detections_per_frame": (
                mean(self.detections_per_frame) if self.detections_per_frame else 0.0
            ),
        }

    def write_summary(self, output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(self.summary(), file, indent=4, ensure_ascii=False)
