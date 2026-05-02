from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from football_number.tracking_export import export_all_tracking


if __name__ == "__main__":
    outputs = export_all_tracking()
    for output in outputs:
        print(f"tracking json written to {output}")
