from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import TeamColorConfig


@dataclass(frozen=True)
class TeamPrediction:
    team_id: str
    confidence: float
    color_bgr: tuple[int, int, int]
    measured_bgr: tuple[int, int, int]


def _clip_bbox(frame: np.ndarray, bbox_xyxy: list[float]) -> tuple[int, int, int, int] | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    left = max(0, min(width, int(round(x1))))
    right = max(0, min(width, int(round(x2))))
    top = max(0, min(height, int(round(y1))))
    bottom = max(0, min(height, int(round(y2))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def crop_relative(frame: np.ndarray, bbox_xyxy: list[float], x_range: tuple[float, float], y_range: tuple[float, float]) -> np.ndarray | None:
    clipped = _clip_bbox(frame, bbox_xyxy)
    if clipped is None:
        return None
    left, top, right, bottom = clipped
    width = right - left
    height = bottom - top
    inner_left = left + int(round(width * x_range[0]))
    inner_right = left + int(round(width * x_range[1]))
    inner_top = top + int(round(height * y_range[0]))
    inner_bottom = top + int(round(height * y_range[1]))
    if inner_right <= inner_left or inner_bottom <= inner_top:
        return None
    crop = frame[inner_top:inner_bottom, inner_left:inner_right]
    return crop if crop.size else None


class ConfiguredTeamClassifier:
    def __init__(self, config: TeamColorConfig) -> None:
        if len(config.colors_bgr) < 2:
            raise ValueError("At least two team colors must be configured")
        self.config = config
        self.colors_bgr = {
            team_id: np.asarray(color, dtype=np.float32)
            for team_id, color in config.colors_bgr.items()
        }
        self.colors_hsv = {
            team_id: cv2.cvtColor(color.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(3).astype(np.float32)
            for team_id, color in self.colors_bgr.items()
        }

    def predict(self, frame: np.ndarray, bbox_xyxy: list[float]) -> TeamPrediction | None:
        crop = crop_relative(
            frame,
            bbox_xyxy,
            self.config.torso_x_range,
            self.config.torso_y_range,
        )
        if crop is None:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        mask = (saturation > 25) & (value > 35)
        pixels_bgr = crop[mask] if np.any(mask) else crop.reshape(-1, 3)
        pixels_hsv = hsv[mask] if np.any(mask) else hsv.reshape(-1, 3)
        if len(pixels_bgr) == 0:
            return None

        measured_bgr = np.median(pixels_bgr.astype(np.float32), axis=0)
        measured_hsv = np.median(pixels_hsv.astype(np.float32), axis=0)
        distances: list[tuple[str, float]] = []
        for team_id, target_bgr in self.colors_bgr.items():
            target_hsv = self.colors_hsv[team_id]
            hue_delta = abs(float(measured_hsv[0] - target_hsv[0]))
            hue_delta = min(hue_delta, 180.0 - hue_delta) / 90.0
            sat_delta = abs(float(measured_hsv[1] - target_hsv[1])) / 255.0
            val_delta = abs(float(measured_hsv[2] - target_hsv[2])) / 255.0
            bgr_delta = float(np.linalg.norm((measured_bgr - target_bgr) / 255.0))
            distances.append((team_id, 0.50 * hue_delta + 0.20 * sat_delta + 0.15 * val_delta + 0.15 * bgr_delta))

        distances.sort(key=lambda item: item[1])
        best_team, best_distance = distances[0]
        second_distance = distances[1][1] if len(distances) > 1 else best_distance + 1.0
        confidence = max(0.0, min(1.0, (second_distance - best_distance) / max(second_distance, 1e-6)))
        if confidence < self.config.min_confidence:
            return None
        measured_tuple = tuple(int(value) for value in np.clip(np.rint(measured_bgr), 0, 255).astype(np.uint8).tolist())
        color_tuple = tuple(int(value) for value in self.colors_bgr[best_team].astype(np.uint8).tolist())
        return TeamPrediction(
            team_id=best_team,
            confidence=confidence,
            color_bgr=color_tuple,
            measured_bgr=measured_tuple,
        )

