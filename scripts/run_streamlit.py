from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "streamlit_app.py")],
        check=True,
    )

