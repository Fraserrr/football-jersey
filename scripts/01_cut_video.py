from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from football_number.video_clip import cut_video


if __name__ == "__main__":
    output = cut_video()
    print(f"clip written to {output}")
