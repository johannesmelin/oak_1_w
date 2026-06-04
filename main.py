from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def run() -> None:
    from oak1w_tracker.web_app import main

    raise SystemExit(main())


if __name__ == "__main__":
    run()
