from __future__ import annotations

import json
from collections import defaultdict
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from .batch import discover_mp4_clips, output_path_for_clip
from .config import ASSIGNMENT, AssignmentConfig
from .ocr import TemplateDigitRecognizer
from .path_utils import ensure_parent, resolve_wsl_path
from .team_color import ConfiguredTeamClassifier


def _player_tracks(frame_payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [track for track in frame_payload.get("tracks", []) if track.get("label") == "player"]


def _weighted_winner(items: list[tuple[str, float]]) -> tuple[str | None, float, dict[str, Any]]:
    if not items:
        return None, 0.0, {
            "vote_count": 0,
            "winner_vote_count": 0,
            "dominance": 0.0,
            "average_confidence": 0.0,
            "weighted_score": 0.0,
        }
    scores: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for value, confidence in items:
        scores[value] += max(0.0, float(confidence))
        counts[value] += 1
    total = sum(scores.values())
    if total <= 0.0:
        return None, 0.0, {
            "vote_count": len(items),
            "winner_vote_count": 0,
            "dominance": 0.0,
            "average_confidence": 0.0,
            "weighted_score": 0.0,
        }
    winner, score = max(scores.items(), key=lambda item: item[1])
    dominance = score / total
    average_confidence = score / max(counts[winner], 1)
    support = min(1.0, 0.55 + 0.15 * counts[winner])
    weighted_score = min(1.0, dominance * average_confidence * support)
    return winner, weighted_score, {
        "vote_count": len(items),
        "winner_vote_count": counts[winner],
        "dominance": dominance,
        "average_confidence": average_confidence,
        "weighted_score": weighted_score,
        "winner_score_sum": score,
    }


def _process_track_observation(
    *,
    frame,
    frame_payload: dict[str, Any],
    track: dict[str, Any],
    team_classifier: ConfiguredTeamClassifier,
    digit_recognizer: TemplateDigitRecognizer,
) -> tuple[int, dict[str, Any], tuple[str, float] | None, tuple[str, float] | None]:
    track_id = int(track["track_id"])
    bbox = [float(value) for value in track["bbox_xyxy"]]

    team_prediction = team_classifier.predict(frame, bbox)
    ocr_prediction = digit_recognizer.recognize_player_crop(frame, bbox)

    observation: dict[str, Any] = {
        "frame_index": int(frame_payload.get("frame_index", 0)),
        "timestamp_seconds": frame_payload.get("timestamp_seconds"),
        "track_id": track_id,
        "bbox_xyxy": bbox,
    }
    team_vote: tuple[str, float] | None = None
    number_vote: tuple[str, float] | None = None

    if team_prediction is not None:
        team_vote = (team_prediction.team_id, team_prediction.confidence)
        observation["team"] = {
            "id": team_prediction.team_id,
            "confidence": team_prediction.confidence,
            "configured_color_bgr": list(team_prediction.color_bgr),
            "measured_color_bgr": list(team_prediction.measured_bgr),
        }
    if ocr_prediction is not None:
        number_vote = (ocr_prediction.text, ocr_prediction.confidence)
        observation["number"] = {
            "text": ocr_prediction.text,
            "confidence": ocr_prediction.confidence,
            "digit_confidences": ocr_prediction.digit_confidences,
            "method": ocr_prediction.method,
        }
    return track_id, observation, team_vote, number_vote


def assign_jersey_numbers(config: AssignmentConfig = ASSIGNMENT) -> Path:
    input_video_path = resolve_wsl_path(config.input_video_path)
    tracking_json_path = resolve_wsl_path(config.tracking_json_path)
    output_path = resolve_wsl_path(config.output_json_path)
    ensure_parent(output_path)

    tracking_payload = json.loads(tracking_json_path.read_text(encoding="utf-8"))
    frames = tracking_payload.get("frames", [])
    if not isinstance(frames, list):
        raise ValueError("tracking json must contain a frames list")

    capture = cv2.VideoCapture(str(input_video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_video_path}")

    team_classifier = ConfiguredTeamClassifier(config.team)
    digit_recognizer = TemplateDigitRecognizer(config.ocr)

    observations: list[dict[str, Any]] = []
    team_votes: dict[int, list[tuple[str, float]]] = defaultdict(list)
    number_votes: dict[int, list[tuple[str, float]]] = defaultdict(list)
    sample_counts: dict[int, int] = defaultdict(int)

    max_samples = config.ocr.max_samples_per_track
    max_workers = max(1, int(config.ocr.parallel_workers))
    progress = tqdm(frames, desc="Jersey OCR", unit="frame")
    try:
        with (ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else nullcontext(None)) as executor:
            for frame_payload in progress:
                frame_index = int(frame_payload.get("frame_index", 0))
                if frame_index % config.ocr.sample_stride_frames != 0:
                    continue
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok or frame is None:
                    continue

                tracks_to_process: list[dict[str, Any]] = []
                for track in _player_tracks(frame_payload):
                    track_id = int(track["track_id"])
                    if sample_counts[track_id] >= max_samples:
                        continue
                    sample_counts[track_id] += 1
                    tracks_to_process.append(track)
                if not tracks_to_process:
                    continue

                if executor is None:
                    results = [
                        _process_track_observation(
                            frame=frame,
                            frame_payload=frame_payload,
                            track=track,
                            team_classifier=team_classifier,
                            digit_recognizer=digit_recognizer,
                        )
                        for track in tracks_to_process
                    ]
                else:
                    futures = [
                        executor.submit(
                            _process_track_observation,
                            frame=frame,
                            frame_payload=frame_payload,
                            track=track,
                            team_classifier=team_classifier,
                            digit_recognizer=digit_recognizer,
                        )
                        for track in tracks_to_process
                    ]
                    results = [future.result() for future in futures]

                for track_id, observation, team_vote, number_vote in results:
                    if team_vote is not None:
                        team_votes[track_id].append(team_vote)
                    if number_vote is not None:
                        number_votes[track_id].append(number_vote)
                    observations.append(observation)
    finally:
        capture.release()

    assignments: dict[str, dict[str, Any]] = {}
    track_ids = sorted(set(sample_counts) | set(team_votes) | set(number_votes))
    for track_id in track_ids:
        team_id, team_confidence, team_stats = _weighted_winner(team_votes[track_id])
        number, number_confidence, number_stats = _weighted_winner(number_votes[track_id])
        number_has_vote = number is not None
        if number is None:
            number = config.ocr.fallback_number_when_no_vote
        number_is_confident = bool(number_has_vote and number_confidence >= config.ocr.min_assignment_confidence)

        sample_count = sample_counts.get(track_id, 0)
        has_enough_samples = sample_count >= config.ocr.min_track_samples
        label_team = team_id if team_id is not None else "?"
        label_number = number
        assignments[str(track_id)] = {
            "track_id": track_id,
            "team_id": team_id,
            "team_confidence": team_confidence,
            "jersey_number": number,
            "number_confidence": number_confidence,
            "number_is_guess": not number_is_confident,
            "number_has_ocr_vote": number_has_vote,
            "team_vote_stats": team_stats,
            "number_vote_stats": number_stats,
            "label": f"{label_team}-{label_number}",
            "sample_count": sample_count,
            "assigned": bool(has_enough_samples and team_id is not None and number_is_confident),
            "has_guess": bool(has_enough_samples and team_id is not None and number is not None),
        }

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": str(input_video_path),
        "source_tracking_json": str(tracking_json_path),
        "team_colors_bgr": {team_id: list(color) for team_id, color in config.team.colors_bgr.items()},
        "ocr": {
            "recognizer": "OpenCV template OCR baseline",
            "sample_stride_frames": config.ocr.sample_stride_frames,
            "max_samples_per_track": config.ocr.max_samples_per_track,
            "min_digit_confidence": config.ocr.min_digit_confidence,
            "min_assignment_confidence": config.ocr.min_assignment_confidence,
        },
        "assignments": assignments,
        "observations": observations,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def assign_all_jersey_numbers(config: AssignmentConfig = ASSIGNMENT) -> list[Path]:
    outputs: list[Path] = []
    for clip_path in discover_mp4_clips(config.clips_dir):
        tracking_json_path = output_path_for_clip(
            config.tracking_json_dir,
            clip_path,
            config.tracking_suffix,
        )
        output_path = output_path_for_clip(config.output_dir, clip_path, config.output_suffix)
        clip_config = replace(
            config,
            input_video_path=clip_path,
            tracking_json_path=tracking_json_path,
            output_json_path=output_path,
        )
        outputs.append(assign_jersey_numbers(clip_config))
    return outputs
