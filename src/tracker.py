"""Tracking helpers with a simple IoU fallback tracker."""

from __future__ import annotations

from typing import Any

import config


def bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x_right - x_left)
    intersection_height = max(0.0, y_bottom - y_top)
    intersection_area = intersection_width * intersection_height

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


class ObjectTracker:

    def __init__(self, iou_threshold: float = 0.35, max_missing_frames: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.next_track_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not config.TRACKING_ENABLED:
            return [{**detection, "track_id": None} for detection in detections]

        assigned_track_ids: set[int] = set()
        tracked_detections: list[dict[str, Any]] = []

        for detection in detections:
            best_track_id = None
            best_iou = 0.0

            for track_id, track in self.tracks.items():
                if track_id in assigned_track_ids:
                    continue
                if detection["class_id"] != track["class_id"]:
                    continue

                iou = bbox_iou(detection["bbox"], track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_track_id is None or best_iou < self.iou_threshold:
                best_track_id = self.next_track_id
                self.next_track_id += 1

            assigned_track_ids.add(best_track_id)
            self.tracks[best_track_id] = {
                "bbox": detection["bbox"],
                "class_id": detection["class_id"],
                "missing_frames": 0,
            }
            tracked_detections.append({**detection, "track_id": best_track_id})

        self._age_unmatched_tracks(assigned_track_ids)
        return tracked_detections

    def _age_unmatched_tracks(self, assigned_track_ids: set[int]) -> None:
        for track_id in list(self.tracks.keys()):
            if track_id in assigned_track_ids:
                continue

            self.tracks[track_id]["missing_frames"] += 1
            if self.tracks[track_id]["missing_frames"] > self.max_missing_frames:
                del self.tracks[track_id]
