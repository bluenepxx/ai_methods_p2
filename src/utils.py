"""Shared utility functions for paths and CSV logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


CSV_COLUMNS = [
    "detected",
    "frame_no",
    "time_sec",
    "track_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "bbox_width",
    "bbox_height",
    "bbox_area",
    "fps",
]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root() / path


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_csv_header(csv_writer: csv.DictWriter) -> None:
    csv_writer.writeheader()


def build_csv_rows(
    frame_no: int,
    time_sec: float,
    detections: list[dict[str, Any]],
    fps: float,
) -> list[dict[str, Any]]:
    if not detections:
        return [
            {
                "detected": 0,
                "frame_no": frame_no,
                "time_sec": f"{time_sec:.3f}",
                "track_id": "",
                "class_id": "",
                "class_name": "",
                "confidence": "",
                "x1": "",
                "y1": "",
                "x2": "",
                "y2": "",
                "bbox_width": "",
                "bbox_height": "",
                "bbox_area": "",
                "fps": f"{fps:.3f}",
            }
        ]

    rows = []
    for detection in detections:
        x1, y1, x2, y2 = [float(value) for value in detection["bbox"]]
        bbox_width = max(0.0, x2 - x1)
        bbox_height = max(0.0, y2 - y1)
        rows.append(
            {
                "detected": 1,
                "frame_no": frame_no,
                "time_sec": f"{time_sec:.3f}",
                "track_id": detection.get("track_id") if detection.get("track_id") is not None else "",
                "class_id": detection.get("class_id", ""),
                "class_name": detection.get("class_name", ""),
                "confidence": f"{float(detection.get('confidence', 0.0)):.6f}",
                "x1": f"{x1:.2f}",
                "y1": f"{y1:.2f}",
                "x2": f"{x2:.2f}",
                "y2": f"{y2:.2f}",
                "bbox_width": f"{bbox_width:.2f}",
                "bbox_height": f"{bbox_height:.2f}",
                "bbox_area": f"{bbox_width * bbox_height:.2f}",
                "fps": f"{fps:.3f}",
            }
        )
    return rows
