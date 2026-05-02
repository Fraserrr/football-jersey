from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from .batch import discover_mp4_clips, output_path_for_clip
from .config import VISUALIZATION, VisualizationConfig
from .path_utils import ensure_parent, resolve_wsl_path


class _OpenCvVideoWriter:
    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {output_path}")

    def write(self, frame) -> None:
        self.writer.write(frame)

    def release(self) -> None:
        self.writer.release()


class _FfmpegVideoWriter:
    def __init__(self, output_path: Path, fps: float, width: int, height: int, config: VisualizationConfig) -> None:
        command = [
            config.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            config.x264_preset,
            "-crf",
            str(config.x264_crf),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, frame) -> None:
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        self.process.stdin.write(frame.tobytes())

    def release(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg video encoding failed with exit code {return_code}")


def _build_video_writer(output_path: Path, fps: float, width: int, height: int, config: VisualizationConfig):
    if config.use_ffmpeg_encoder:
        try:
            return _FfmpegVideoWriter(output_path, fps, width, height, config)
        except OSError:
            return _OpenCvVideoWriter(output_path, fps, width, height)
    return _OpenCvVideoWriter(output_path, fps, width, height)


def _color_for_track(track: dict[str, Any], assignment: dict[str, Any] | None, team_colors: dict[str, tuple[int, int, int]]) -> tuple[int, int, int]:
    if assignment is not None:
        team_id = assignment.get("team_id")
        if isinstance(team_id, str) and team_id in team_colors:
            return team_colors[team_id]
    if track.get("label") == "ball":
        return (45, 156, 255)
    return (66, 214, 164)


def _draw_label(
    frame,
    bbox: list[float],
    label: str,
    color: tuple[int, int, int],
    *,
    thickness: int,
    font_scale: float,
) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in bbox)
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    label_top = max(0, y1 - text_h - baseline - 8)
    label_bottom = label_top + text_h + baseline + 8
    label_right = min(width - 1, x1 + text_w + 12)
    cv2.rectangle(frame, (x1, label_top), (label_right, label_bottom), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 6, label_bottom - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (16, 24, 20),
        2,
        cv2.LINE_AA,
    )


def visualize_results(config: VisualizationConfig = VISUALIZATION) -> Path:
    input_video_path = resolve_wsl_path(config.input_video_path)
    tracking_json_path = resolve_wsl_path(config.tracking_json_path)
    assignment_json_path = resolve_wsl_path(config.assignment_json_path)
    output_path = resolve_wsl_path(config.output_video_path)
    ensure_parent(output_path)

    tracking_payload = json.loads(tracking_json_path.read_text(encoding="utf-8"))
    assignment_payload = json.loads(assignment_json_path.read_text(encoding="utf-8"))
    frames = tracking_payload.get("frames", [])
    assignments = assignment_payload.get("assignments", {})
    team_colors = {
        team_id: tuple(int(value) for value in color)
        for team_id, color in assignment_payload.get("team_colors_bgr", {}).items()
    }

    capture = cv2.VideoCapture(str(input_video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or tracking_payload.get("fps") or 25.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or tracking_payload.get("width") or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or tracking_payload.get("height") or 0)
    writer = _build_video_writer(output_path, fps, width, height, config)

    try:
        for frame_payload in tqdm(frames, desc="Visualize", unit="frame"):
            frame_index = int(frame_payload.get("frame_index", 0))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue

            for track in frame_payload.get("tracks", []):
                label_type = track.get("label")
                if label_type == "ball" and not config.draw_ball:
                    continue
                bbox = [float(value) for value in track.get("bbox_xyxy", [])]
                if len(bbox) != 4:
                    continue

                assignment = assignments.get(str(track.get("track_id"))) if label_type == "player" else None
                if label_type == "player":
                    if isinstance(assignment, dict):
                        label = assignment.get("label", "?-?")
                        if assignment.get("number_is_guess"):
                            label = f"{label}?"
                    else:
                        label = "?-?"
                elif label_type == "ball":
                    label = "ball"
                else:
                    label = f"{label_type}#{track.get('track_id')}"
                color = _color_for_track(track, assignment if isinstance(assignment, dict) else None, team_colors)
                _draw_label(
                    frame,
                    bbox,
                    label,
                    color,
                    thickness=config.line_thickness,
                    font_scale=config.font_scale,
                )
            writer.write(frame)
    finally:
        capture.release()
        writer.release()

    return output_path


def visualize_all_results(config: VisualizationConfig = VISUALIZATION) -> list[Path]:
    outputs: list[Path] = []
    for clip_path in discover_mp4_clips(config.clips_dir):
        tracking_json_path = output_path_for_clip(
            config.tracking_json_dir,
            clip_path,
            config.tracking_suffix,
        )
        assignment_json_path = output_path_for_clip(
            config.assignment_json_dir,
            clip_path,
            config.assignment_suffix,
        )
        output_video_path = output_path_for_clip(config.output_dir, clip_path, config.output_suffix)
        clip_config = replace(
            config,
            input_video_path=clip_path,
            tracking_json_path=tracking_json_path,
            assignment_json_path=assignment_json_path,
            output_video_path=output_video_path,
        )
        outputs.append(visualize_results(clip_config))
    return outputs
