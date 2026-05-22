"""Optional preprocessing operations for video frames."""

from __future__ import annotations

import cv2

import config


def apply_clahe(frame):
    lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_frame)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l_channel = clahe.apply(l_channel)

    enhanced_lab = cv2.merge((enhanced_l_channel, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def resize_frame(frame, width: int):
    """Resize a frame while preserving aspect ratio."""
    height, current_width = frame.shape[:2]
    if current_width == 0:
        return frame

    scale = width / current_width
    new_height = int(height * scale)
    return cv2.resize(frame, (width, new_height), interpolation=cv2.INTER_AREA)


def preprocess_frame(frame):
    processed = frame

    if config.USE_CLAHE:
        processed = apply_clahe(processed)

    if config.USE_RESIZE:
        processed = resize_frame(processed, config.RESIZE_WIDTH)

    return processed
