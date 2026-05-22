"""YOLOv8 based object detection utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import YOLO

import config


class YOLODetector:

    def __init__(self, model_path: str | Path = config.MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.model = YOLO(str(self.model_path))
        self.class_names = self.model.names

    def detect(self, frame: Any) -> list[dict[str, Any]]:
        """Run YOLO prediction on one frame."""
        results = self.model.predict(
            source=frame,
            conf=config.CONF_THRESHOLD,
            imgsz=config.IMG_SIZE,
            iou=config.IOU_THRESHOLD,
            device=config.DEVICE,
            verbose=False,
        )
        return self._parse_result(results[0])

    def track(self, frame: Any, tracker_type: str = config.TRACKER_TYPE) -> list[dict[str, Any]]:
       
        tracker_config = "bytetrack.yaml" if tracker_type.lower() == "bytetrack" else tracker_type
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=tracker_config,
            conf=config.CONF_THRESHOLD,
            imgsz=config.IMG_SIZE,
            iou=config.IOU_THRESHOLD,
            device=config.DEVICE,
            verbose=False,
        )
        return self._parse_result(results[0], include_track_ids=True)

    def _parse_result(self, result: Any, include_track_ids: bool = False) -> list[dict[str, Any]]:
        detections: list[dict[str, Any]] = []
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        track_ids = None

        if include_track_ids and getattr(boxes, "id", None) is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)

        for index, bbox in enumerate(xyxy):
            class_id = int(classes[index])
            detections.append(
                {
                    "track_id": int(track_ids[index]) if track_ids is not None else None,
                    "bbox": [float(value) for value in bbox],
                    "confidence": float(confs[index]),
                    "class_id": class_id,
                    "class_name": str(self.class_names.get(class_id, "target")),
                }
            )

        return detections
