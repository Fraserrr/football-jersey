from __future__ import annotations

import re
import sys
from pathlib import Path

from .config import REFERENCE_PROJECT_ROOT

_WINDOWS_DRIVE_RE = re.compile(r"^([a-zA-Z]):[\\/](.*)$")


def ensure_reference_project_on_path() -> None:
    reference = str(REFERENCE_PROJECT_ROOT)
    if reference not in sys.path:
        sys.path.insert(0, reference)


def resolve_wsl_path(path: str | Path) -> Path:
    raw = str(path)
    match = _WINDOWS_DRIVE_RE.match(raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(raw).expanduser()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def parse_timestamp(value: str) -> float:
    parts = value.strip().split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"Unsupported timestamp: {value!r}")


def format_seconds(seconds: float) -> str:
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining = seconds - hours * 3600 - minutes * 60
    return f"{hours:02d}:{minutes:02d}:{remaining:06.3f}"

