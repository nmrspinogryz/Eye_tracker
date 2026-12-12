"""Start the gaze tracker (see README.md). The code lives in the gazetrack package."""

from __future__ import annotations

try:
    # cv2 and mediapipe must load before PyQt5 on Windows, or mediapipe's DLLs fail.
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    import numpy  # noqa: F401
    import PyQt5  # noqa: F401
except ImportError as exc:
    raise SystemExit(
        f"Missing dependency ({exc}). Install the packages with: "
        "python -m pip install -r requirements.txt"
    ) from exc

from gazetrack.ui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
