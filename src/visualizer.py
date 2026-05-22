"""Drawing utilities for detection and tracking results."""

from __future__ import annotations

from typing import Any

import cv2

import config


BOX_COLOR = (60, 180, 75)
TEXT_COLOR = (255, 255, 255)
TEXT_BG_COLOR = (45, 45, 45)
INFO_COLOR = (245, 245, 245)


def draw_results(frame: Any, detections: list[dict[str, Any]], fps: float) -> Any:
    output = frame.copy()

    for detection in detections:
        x1, y1, x2, y2 = [int(value) for value in detection["bbox"]]
        class_name = detection.get("class_name") or "target"
        confidence = detection.get("confidence")
        track_id = detection.get("track_id")

        cv2.rectangle(output, (x1, y1), (x2, y2), BOX_COLOR, 2, lineType=cv2.LINE_AA)
        label = _build_label(class_name, track_id, confidence)
        _draw_label(output, label, x1, y1)

    info_text = f"detections: {len(detections)}"
    if config.VISUALIZE_FPS:
        info_text = f"fps: {fps:.1f} | {info_text}"

    cv2.putText(
        output,
        info_text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        INFO_COLOR,
        2,
        lineType=cv2.LINE_AA,
    )
    return output


def _build_label(class_name: str, track_id: int | None, confidence: float | None) -> str:
    label = class_name or "target"

    if config.VISUALIZE_TRACK_ID and track_id is not None:
        label += f" ID:{track_id}"

    if config.VISUALIZE_CONFIDENCE and confidence is not None:
        label += f" {confidence:.2f}"

    return label


def _draw_label(frame: Any, label: str, x: int, y: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    text_width, text_height = text_size

    label_y = max(y, text_height + 8)
    top_left = (x, label_y - text_height - baseline - 6)
    bottom_right = (x + text_width + 8, label_y + baseline - 2)

    cv2.rectangle(frame, top_left, bottom_right, TEXT_BG_COLOR, -1)
    cv2.putText(
        frame,
        label,
        (x + 4, label_y - 6),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        lineType=cv2.LINE_AA,
    )
