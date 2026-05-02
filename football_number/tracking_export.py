from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from .batch import discover_mp4_clips, output_path_for_clip
from .config import TRACKING, TrackingConfig
from .path_utils import ensure_parent, ensure_reference_project_on_path, resolve_wsl_path


def _record_detection(record: Any) -> dict[str, Any]:
    return {
        "label": str(record.label),
        "bbox_xyxy": [float(value) for value in record.bbox_xyxy],
        "confidence": float(record.confidence),
    }


def _record_track(record: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "track_id": int(record.track_id),
        "label": str(record.label),
        "bbox_xyxy": [float(value) for value in record.bbox_xyxy],
        "confidence": float(record.confidence),
    }
    if getattr(record, "team", None) is not None:
        payload["team"] = int(record.team)
    if getattr(record, "team_color", None) is not None:
        payload["team_color_bgr"] = [int(value) for value in record.team_color]
    return payload


def export_tracking(config: TrackingConfig = TRACKING) -> Path:
    ensure_reference_project_on_path()
    from football_tracking.tracking.detector import get_detector
    from football_tracking.tracking.tracker import ByteTracker

    input_path = resolve_wsl_path(config.input_video_path)
    output_path = resolve_wsl_path(config.output_json_path)
    ensure_parent(output_path)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if config.frame_limit is not None:
        total_for_progress = min(total_frames, config.frame_limit) if total_frames > 0 else config.frame_limit
    else:
        total_for_progress = total_frames if total_frames > 0 else None

    detector = get_detector(
        config.weights_path,
        confidence=config.confidence,
        device=config.device,
        imgsz=config.image_size,
        use_tensorrt=config.use_tensorrt,
        trt_batch_size=config.trt_batch_size,
        trt_workspace_gb=config.trt_workspace_gb,
        trt_half=config.trt_half,
        trt_dynamic=config.trt_dynamic,
    )
    tracker = ByteTracker()

    frames: list[dict[str, Any]] = []
    frame_index = 0
    progress = tqdm(total=total_for_progress, desc="YOLO + ByteTrack", unit="frame")
    try:
        while True:
            if config.frame_limit is not None and frame_index >= config.frame_limit:
                break
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            detections, detection_records = detector.predict(frame)
            _, track_records = tracker.update(detections)
            frames.append(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / fps,
                    "detections": [_record_detection(item) for item in detection_records],
                    "tracks": [_record_track(item) for item in track_records],
                }
            )
            frame_index += 1
            progress.update(1)
    finally:
        progress.close()
        capture.release()

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": str(input_path),
        "fps": fps,
        "width": width,
        "height": height,
        "reported_total_frames": total_frames,
        "exported_frames": len(frames),
        "detector": {
            "weights_path": str(config.weights_path),
            "confidence": config.confidence,
            "device": config.device,
            "image_size": config.image_size,
            "use_tensorrt": config.use_tensorrt,
        },
        "tracker": {"name": "reference-system ByteTracker(supervision.ByteTrack)"},
        "frames": frames,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def export_all_tracking(config: TrackingConfig = TRACKING) -> list[Path]:
    outputs: list[Path] = []
    for clip_path in discover_mp4_clips(config.clips_dir):
        output_path = output_path_for_clip(config.output_dir, clip_path, config.output_suffix)
        clip_config = replace(
            config,
            input_video_path=clip_path,
            output_json_path=output_path,
        )
        outputs.append(export_tracking(clip_config))
    return outputs
