from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PROJECT_ROOT = PROJECT_ROOT / "reference-system" / "football_tracking"
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "data" / "clips"
DEFAULT_EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
DEFAULT_VISUALIZATIONS_DIR = PROJECT_ROOT / "data" / "visualizations"
DEFAULT_CLIP_OUTPUT_PATH = PROJECT_ROOT / "data" / "clips" / "match_12_13_corner.mp4"
DEFAULT_TRACKING_JSON_PATH = PROJECT_ROOT / "data" / "exports" / "tracking_result.json"
DEFAULT_ASSIGNMENT_JSON_PATH = PROJECT_ROOT / "data" / "exports" / "jersey_assignments.json"


@dataclass(frozen=True)
class ClipConfig:
    # Windows paths such as r"C:\Users\name\Videos\match.mp4" are accepted and
    # converted to /mnt/c/... automatically under WSL.
    input_video_path: Path | str = Path("/mnt/d/My_Files/_Research/足协项目/足球视频数据采集/1【天下足球网www.txzqw.me】1月17日 25-26赛季英超第22轮 曼联VS曼城 4K国语.mp4")
    output_video_path: Path = DEFAULT_CLIP_OUTPUT_PATH
    start_time: str = "00:12:46"
    end_time: str = "00:13:44"
    ffmpeg_bin: str = "ffmpeg"
    stream_copy: bool = True
    overwrite: bool = True


@dataclass(frozen=True)
class TrackingConfig:
    input_video_path: Path = DEFAULT_CLIP_OUTPUT_PATH
    output_json_path: Path = DEFAULT_TRACKING_JSON_PATH
    clips_dir: Path = DEFAULT_CLIPS_DIR
    output_dir: Path = DEFAULT_EXPORTS_DIR
    output_suffix: str = ".tracking.json"
    weights_path: Path = REFERENCE_PROJECT_ROOT / "models" / "best.pt"
    confidence: float = 0.1
    device: str = "auto"
    image_size: int | None = None
    # The reference TensorRT engine is built for the original 3-camera batch.
    # This project processes one clip at a time, so default to the .pt model.
    use_tensorrt: bool = False
    trt_batch_size: int = 1
    trt_workspace_gb: float = 4.0
    trt_half: bool = True
    trt_dynamic: bool = True
    frame_limit: int | None = None


@dataclass(frozen=True)
class TeamColorConfig:
    # OpenCV uses BGR order. Replace these defaults with the two real kit colors.
    colors_bgr: dict[str, tuple[int, int, int]]
    min_confidence: float = 0.12
    torso_y_range: tuple[float, float] = (0.18, 0.62)
    torso_x_range: tuple[float, float] = (0.22, 0.78)


@dataclass(frozen=True)
class JerseyOcrConfig:
    sample_stride_frames: int = 8
    max_samples_per_track: int = 28
    min_track_samples: int = 1
    min_digit_confidence: float = 0.46
    min_assignment_confidence: float = 0.42
    fallback_number_when_no_vote: str = "0"
    resize_long_side: int = 128
    early_accept_confidence: float = 0.68
    ocr_device: str = "auto"
    parallel_workers: int = 4
    torso_y_range: tuple[float, float] = (0.08, 0.66)
    torso_x_range: tuple[float, float] = (0.14, 0.86)
    crop_windows: tuple[tuple[float, float, float, float], ...] = (
        (0.14, 0.08, 0.86, 0.66),
        (0.20, 0.10, 0.80, 0.58),
        (0.26, 0.12, 0.74, 0.54),
    )
    allow_two_digit_numbers: bool = True
    debug_crop_dir: Path | None = None


@dataclass(frozen=True)
class AssignmentConfig:
    input_video_path: Path = DEFAULT_CLIP_OUTPUT_PATH
    tracking_json_path: Path = DEFAULT_TRACKING_JSON_PATH
    output_json_path: Path = DEFAULT_ASSIGNMENT_JSON_PATH
    clips_dir: Path = DEFAULT_CLIPS_DIR
    tracking_json_dir: Path = DEFAULT_EXPORTS_DIR
    output_dir: Path = DEFAULT_EXPORTS_DIR
    tracking_suffix: str = ".tracking.json"
    output_suffix: str = ".jersey_assignments.json"
    team: TeamColorConfig = field(
        default_factory=lambda: TeamColorConfig(
            colors_bgr={
                "A": (38, 34, 142),
                "B": (199, 176, 111),
            }
        )
    )
    ocr: JerseyOcrConfig = field(default_factory=JerseyOcrConfig)


@dataclass(frozen=True)
class VisualizationConfig:
    input_video_path: Path = DEFAULT_CLIP_OUTPUT_PATH
    tracking_json_path: Path = DEFAULT_TRACKING_JSON_PATH
    assignment_json_path: Path = DEFAULT_ASSIGNMENT_JSON_PATH
    output_video_path: Path = PROJECT_ROOT / "data" / "visualizations" / "jersey_tracking.mp4"
    clips_dir: Path = DEFAULT_CLIPS_DIR
    tracking_json_dir: Path = DEFAULT_EXPORTS_DIR
    assignment_json_dir: Path = DEFAULT_EXPORTS_DIR
    output_dir: Path = DEFAULT_VISUALIZATIONS_DIR
    tracking_suffix: str = ".tracking.json"
    assignment_suffix: str = ".jersey_assignments.json"
    output_suffix: str = "_jersey_tracking.mp4"
    draw_ball: bool = True
    line_thickness: int = 2
    font_scale: float = 0.72
    ffmpeg_bin: str = "ffmpeg"
    use_ffmpeg_encoder: bool = True
    x264_crf: int = 18
    x264_preset: str = "slow"


CLIP = ClipConfig()
TRACKING = TrackingConfig()
ASSIGNMENT = AssignmentConfig()
VISUALIZATION = VisualizationConfig()
