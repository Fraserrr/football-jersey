from __future__ import annotations

from pathlib import Path

from .path_utils import resolve_wsl_path


def discover_mp4_clips(clips_dir: Path) -> list[Path]:
    resolved_dir = resolve_wsl_path(clips_dir)
    if not resolved_dir.exists():
        raise FileNotFoundError(f"Clips directory not found: {resolved_dir}")
    clips = sorted(path for path in resolved_dir.glob("*.mp4") if path.is_file())
    if not clips:
        raise FileNotFoundError(f"No .mp4 clips found in: {resolved_dir}")
    return clips


def output_path_for_clip(output_dir: Path, clip_path: Path, suffix: str) -> Path:
    return resolve_wsl_path(output_dir) / f"{clip_path.stem}{suffix}"

