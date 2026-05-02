from __future__ import annotations

import subprocess
from pathlib import Path

from .config import CLIP, ClipConfig
from .path_utils import ensure_parent, parse_timestamp, resolve_wsl_path


def build_ffmpeg_clip_command(config: ClipConfig = CLIP) -> list[str]:
    input_path = resolve_wsl_path(config.input_video_path)
    output_path = resolve_wsl_path(config.output_video_path)
    start_seconds = parse_timestamp(config.start_time)
    end_seconds = parse_timestamp(config.end_time)
    duration = end_seconds - start_seconds
    if duration <= 0:
        raise ValueError("Clip end_time must be later than start_time")

    command = [
        config.ffmpeg_bin,
        "-hide_banner",
        "-y" if config.overwrite else "-n",
        "-ss",
        f"{start_seconds:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{duration:.3f}",
        "-map",
        "0",
    ]
    if config.stream_copy:
        command += ["-c", "copy", "-copy_unknown", "-avoid_negative_ts", "make_zero"]
    else:
        command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "copy"]
    command.append(str(output_path))
    return command


def cut_video(config: ClipConfig = CLIP) -> Path:
    output_path = resolve_wsl_path(config.output_video_path)
    ensure_parent(output_path)
    command = build_ffmpeg_clip_command(config)
    subprocess.run(command, check=True)
    return output_path

