"""Streamlit entry point (dashboards/app.py) delegating to the unified dashboard UI."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard_ui.app_runner import run_app  # noqa: E402

if __name__ == "__main__":
    run_app()
