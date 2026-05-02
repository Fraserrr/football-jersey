from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from football_number.visualization import visualize_all_results


if __name__ == "__main__":
    outputs = visualize_all_results()
    for output in outputs:
        print(f"visualized video written to {output}")
