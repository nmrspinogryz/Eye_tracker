"""Session recording for offline analysis (docs/THEORY.md section 7).

A session folder holds:
    meta.json      screen size, feature dimension, format version
    frames.bin     float64 rows: t, openness, feature_row, raw_x, raw_y, smooth_x, smooth_y
                   (NaN where missing; feature_row -1 when the frame has no eye vector)
    features.f16   float16 eye vectors, one row per frame that has one
    clicks.f16     float16 eye vector of each training click
    events.jsonl   clicks, model fits, detector events, focus states, cues, reminders,
                   self-reports
Recordings contain small, normalised eye images. They stay on this computer.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import config as C

FRAME_COLUMNS = ("t", "openness", "feature_row", "raw_x", "raw_y", "smooth_x", "smooth_y")
FORMAT_VERSION = 1


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


class SessionRecorder:
    def __init__(self, width: int, height: int, feature_dim: int, root: Path = C.SESSIONS_DIR) -> None:
        self.folder = root / time.strftime("%Y%m%d-%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "meta.json").write_text(
            json.dumps(
                {
                    "version": FORMAT_VERSION,
                    "width": width,
                    "height": height,
                    "feature_dim": feature_dim,
                    "frame_columns": FRAME_COLUMNS,
                    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
        )
        self._frames = open(self.folder / "frames.bin", "ab")
        self._features = open(self.folder / "features.f16", "ab")
        self._clicks = open(self.folder / "clicks.f16", "ab")
        self._events = open(self.folder / "events.jsonl", "a", encoding="utf-8")
        self.feature_rows = 0
        self.click_rows = 0
        self.frames = 0
        self._last_flush = time.monotonic()

    def frame(
        self,
        t: float,
        openness: Optional[float],
        features: Optional[np.ndarray],
        raw: Optional[np.ndarray],
        smooth: Optional[np.ndarray],
    ) -> None:
        row = -1
        if features is not None:
            np.asarray(features, dtype=np.float16).tofile(self._features)
            row, self.feature_rows = self.feature_rows, self.feature_rows + 1
        nan2 = (np.nan, np.nan)
        values = (
            t,
            np.nan if openness is None else openness,
            row,
            *(nan2 if raw is None else raw),
            *(nan2 if smooth is None else smooth),
        )
        np.asarray(values, dtype=np.float64).tofile(self._frames)
        self.frames += 1
        self._maybe_flush()

    def click(self, t: float, x: float, y: float, features: Optional[np.ndarray]) -> None:
        row = None
        if features is not None:
            np.asarray(features, dtype=np.float16).tofile(self._clicks)
            row, self.click_rows = self.click_rows, self.click_rows + 1
        self.event("click", t, x=x, y=y, row=row)

    def event(self, kind: str, t: float, **data: Any) -> None:
        self._events.write(json.dumps({"type": kind, "t": t, **_jsonable(data)}) + "\n")
        self._maybe_flush()

    def _maybe_flush(self) -> None:
        if time.monotonic() - self._last_flush > 1.0:
            self.flush()

    def flush(self) -> None:
        for handle in (self._frames, self._features, self._clicks, self._events):
            handle.flush()
        self._last_flush = time.monotonic()

    def close(self) -> None:
        for handle in (self._frames, self._features, self._clicks, self._events):
            handle.close()


@dataclass
class Session:
    folder: Path
    meta: dict
    frames: np.ndarray  # (n, len(FRAME_COLUMNS))
    features: np.ndarray  # (m, D) float32
    click_features: np.ndarray  # (k, D) float32
    events: list[dict]

    def column(self, name: str) -> np.ndarray:
        return self.frames[:, FRAME_COLUMNS.index(name)]

    def of_type(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


def load_session(folder: Path) -> Session:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    dim = int(meta["feature_dim"])
    frames = np.fromfile(folder / "frames.bin", dtype=np.float64)
    frames = frames[: len(frames) // len(FRAME_COLUMNS) * len(FRAME_COLUMNS)].reshape(-1, len(FRAME_COLUMNS))

    def matrix(name: str) -> np.ndarray:
        data = np.fromfile(folder / name, dtype=np.float16)
        return data[: len(data) // dim * dim].reshape(-1, dim).astype(np.float32)

    events = []
    with open(folder / "events.jsonl", encoding="utf-8") as handle:
        for line in handle:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                break  # last line cut off by a crash
    return Session(folder, meta, frames, matrix("features.f16"), matrix("clicks.f16"), events)


def latest_session(root: Path = C.SESSIONS_DIR) -> Optional[Path]:
    if not root.exists():
        return None
    folders = sorted(p for p in root.iterdir() if (p / "meta.json").exists())
    return folders[-1] if folders else None
