"""Quick calibration (THEORY 2.1b): targets step across a grid, you follow them.

The targets lie on a columns x rows grid that is denser in the centre of the screen
than at the edges (eq. 2.1c), visited in snake order (left to right, then right to left
on the next row), so every step is one cell to a predictable place and the eyes can
move almost without reaction delay. A faint ring shows the next target. Targets fade in
and then hold still: no moving rings, which are tiring to follow. Each target is held for SETTLE + SAMPLE seconds (longer at the start of a row);
frames captured during SAMPLE are paired with the target, as a click would be. Frames are
stamped when read, about CAMERA_LAG after capture, so the window is shifted by that lag.
Targets you missed are dropped later by the mapper's outlier test.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from .. import config as C
from ..core.representation import consensus


def centre_weighted(count: int, low: float, high: float, a: Optional[float] = None) -> np.ndarray:
    """count positions from low to high, denser in the middle (eq. 2.1c):
    t evenly spaced in [-1, 1], g(t) = (1 - a) t + a t^3. Spacing is proportional to
    g'(t) = (1 - a) + 3a t^2: (1 - a) at the centre, (1 + 2a) at the ends.
    a defaults to CALIBRATION_CENTRE_DENSITY, read at call time."""
    a = C.CALIBRATION_CENTRE_DENSITY if a is None else a
    t = np.linspace(-1.0, 1.0, count)
    g = (1.0 - a) * t + a * t**3
    return low + (g + 1.0) / 2.0 * (high - low)


def target_grid(width: int, height: int) -> list[tuple[float, float, bool]]:
    """Grid targets in snake order, denser in the centre. Each entry is
    (x, y, starts_row): the first target of a row gets extra settle time."""
    columns, rows = C.CALIBRATION_GRID
    mx, my = C.CALIBRATION_MARGIN
    xs = centre_weighted(columns, mx * width, (1 - mx) * width)
    ys = centre_weighted(rows, my * height, (1 - my) * height)
    points = []
    for r, y in enumerate(ys):
        row = xs if r % 2 == 0 else xs[::-1]
        for c, x in enumerate(row):
            points.append((float(x), float(y), c == 0))
    return points


def duration(index_starts_row: bool) -> tuple[float, float]:
    """(settle, total) seconds for one target."""
    settle = C.CALIBRATION_SETTLE_SECONDS + (C.CALIBRATION_ROW_SETTLE_SECONDS if index_starts_row else 0.0)
    return settle, settle + C.CALIBRATION_SAMPLE_SECONDS


class CalibrationWindow(QWidget):
    """Full-screen, on top of everything. Emits finished(pairs) or cancelled()."""

    finished = pyqtSignal(list)  # [(features, (x, y)), ...]
    cancelled = pyqtSignal()

    def __init__(self, geometry, recent_features) -> None:
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setGeometry(geometry)
        self.recent_features = recent_features  # deque of (timestamp, features), filled by the pipeline
        self.targets = target_grid(geometry.width(), geometry.height())
        self.index = -1
        self.target_start = 0.0
        self.intro_until = time.monotonic() + C.CALIBRATION_INTRO_SECONDS
        self.pending: list[tuple[float, float, tuple[float, float]]] = []  # (window start, end, target)
        self.done_at: Optional[float] = None
        self.pairs: list[tuple[np.ndarray, tuple[float, float]]] = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(10)

    @property
    def scale(self) -> float:
        return math.hypot(self.width(), self.height()) / C.REFERENCE_DIAGONAL

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.timer.stop()
            self.close()
            self.cancelled.emit()

    def _tick(self) -> None:
        now = time.monotonic()
        self._collect_ready(now)
        if self.done_at is not None:
            if now >= self.done_at:  # last window has been filled with lagged frames
                self.timer.stop()
                self.close()
                self.finished.emit(self.pairs)
            return
        if now < self.intro_until:
            self.update()
            return
        if self.index < 0 or now - self.target_start >= self._current()[1]:
            if self.index >= 0:
                settle, total = self._current()
                x, y, _ = self.targets[self.index]
                self.pending.append((self.target_start + settle, self.target_start + total, (x, y)))
            self.index += 1
            self.target_start = now
            if self.index >= len(self.targets):
                self.done_at = now + C.CALIBRATION_CAMERA_LAG_SECONDS + 0.05
                self.hide()
                return
        self.update()

    def _current(self) -> tuple[float, float]:
        return duration(self.targets[self.index][2])

    def _collect_ready(self, now: float) -> None:
        """Pair each finished window once frames captured inside it have arrived."""
        lag = C.CALIBRATION_CAMERA_LAG_SECONDS
        while self.pending and now >= self.pending[0][1] + lag:
            start, end, target = self.pending.pop(0)
            frames = [f for t, f in self.recent_features if start + lag <= t <= end + lag]
            if len(frames) >= C.CALIBRATION_MIN_FRAMES:
                self.pairs.append((consensus(frames), target))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(18, 24, 26, 215))
        now = time.monotonic()
        if now < self.intro_until:
            painter.setPen(QColor(232, 238, 230))
            painter.setFont(QFont("Segoe UI", 20))
            left = math.ceil(self.intro_until - now)
            painter.drawText(
                self.rect(), Qt.AlignCenter,
                f"Quick calibration\n\nFollow the circle as it steps across the screen, row by row.\nKeep your head still.\n\n{left}",
            )
            painter.setFont(QFont("Segoe UI", 11))
            painter.setPen(QColor(150, 160, 160))
            painter.drawText(self.rect().adjusted(0, 0, 0, -30), Qt.AlignHCenter | Qt.AlignBottom, "Esc to cancel")
            painter.end()
            return
        if 0 <= self.index < len(self.targets):
            x, y, _ = self.targets[self.index]
            settle, total = self._current()
            age = now - self.target_start
            s = self.scale
            # Next target, faint, so the eyes know where the step goes (matters at row ends).
            if self.index + 1 < len(self.targets):
                nx, ny, _ = self.targets[self.index + 1]
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(125, 185, 160, 55), 2 * s))
                painter.drawEllipse(QPointF(nx, ny), 9 * s, 9 * s)
            # The target: a quick fade-in, then perfectly still while it is sampled.
            fade = min(1.0, age / C.CALIBRATION_FADE_IN_SECONDS)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(125, 185, 160, int(255 * fade)))
            painter.drawEllipse(QPointF(x, y), 13 * s, 13 * s)
            painter.setBrush(QColor(255, 255, 255, int(255 * fade)))
            painter.drawEllipse(QPointF(x, y), 3.5 * s, 3.5 * s)
            # Overall progress: a thin line along the top edge (text would distract the eyes).
            done = (self.index + min(1.0, age / total)) / len(self.targets)
            painter.fillRect(QRectF(0, 0, self.width() * done, 3), QColor(125, 185, 160, 160))
        painter.end()
