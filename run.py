"""Application entry point for the Placement Intelligence System dashboard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root_dir = Path(__file__).resolve().parent
    app_path = root_dir / "app" / "streamlit_app.py"

    if not app_path.exists():
        print(f"Error: Streamlit application not found at {app_path}", file=sys.stderr)
        return 1

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.headless=false",
    ]
    return subprocess.call(command, cwd=str(root_dir))


if __name__ == "__main__":
    raise SystemExit(main())
