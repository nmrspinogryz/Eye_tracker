"""Click-through translucent overlay: gaze marker (soft area or heatmap), movement arrows, reminders."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtWidgets import QApplication, QWidget

from .. import config as C

ARROW_COLOR = QColor(*C.ARROW_RGBA)
MARKERS = {"area": "Soft area", "heatmap": "Heatmap", "none": "None"}  # key: label in the control panel
REMINDER_SECONDS = 5.0


@dataclass(frozen=True)
class GazeSample:
    x: float
    y: float
    timestamp: float


class HeatmapOverlay(QWidget):
    """Follows the primary screen; emits screen_changed when its geometry changes."""

    screen_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.samples: deque[GazeSample] = deque()
        self.marker = C.MARKER_DEFAULT
        self.show_arrows = C.SHOW_ARROWS_DEFAULT
        # Peak opacity of each marker (0-1), set from the control panel's slider.
        self.opacity = {"area": C.AREA_MAX_OPACITY, "heatmap": C.HEATMAP_MAX_OPACITY}
        self.click_marks: deque[tuple[float, float, float, bool]] = deque(maxlen=20)
        self.reminder_until = 0.0
        self.error_px = 40.0
        self._screen: Optional[object] = None
        QApplication.instance().primaryScreenChanged.connect(lambda _s: self._follow_primary_screen())
        self._follow_primary_screen(initial=True)

    def _follow_primary_screen(self, initial: bool = False) -> None:
        screen = QApplication.primaryScreen()
        if screen is not self._screen:
            if self._screen is not None:
                try:
                    self._screen.geometryChanged.disconnect(self._screen_resized)
                except TypeError:
                    pass
            self._screen = screen
            screen.geometryChanged.connect(self._screen_resized)
        self.setGeometry(screen.geometry())
        if not initial:
            self.screen_changed.emit()

    def _screen_resized(self, _geometry: object) -> None:
        self._follow_primary_screen()

    @property
    def pixel_scale(self) -> float:
        return math.hypot(self.width(), self.height()) / C.REFERENCE_DIAGONAL

    def add_gaze(self, x: float, y: float, timestamp: float) -> None:
        self.samples.append(GazeSample(x, y, timestamp))
        if self.marker == "area":
            self.update()  # follow every camera frame, not just the 10 Hz refresh

    def set_marker(self, marker: str) -> None:
        self.marker = marker
        self.update()

    def set_opacity(self, opacity: float) -> None:
        """Peak opacity of the current marker, kept within OPACITY_RANGE."""
        if self.marker in self.opacity:
            low, high = C.OPACITY_RANGE
            self.opacity[self.marker] = min(max(float(opacity), low), high)
            self.update()

    def set_show_arrows(self, show: bool) -> None:
        self.show_arrows = show
        self.update()

    def mark_click(self, x: float, y: float, used: bool) -> None:
        self.click_marks.append((x, y, time.monotonic(), used))
        self.update()

    def show_reminder(self) -> None:
        self.reminder_until = time.monotonic() + REMINDER_SECONDS
        self.update()
        QApplication.beep()

    # -- painting -----------------------------------------------------------------------
    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        now = time.monotonic()
        while self.samples and now - self.samples[0].timestamp > C.HISTORY_SECONDS:
            self.samples.popleft()

        if self.marker in ("heatmap", "area"):
            layer = self._render_heatmap(now) if self.marker == "heatmap" else self._render_area(now)
            if layer is not None:
                painter.drawImage(layer[1], layer[0])
        if self.show_arrows:
            self._draw_vector_field(painter, now)
        self._draw_click_marks(painter, now)
        if now < self.reminder_until:
            box = QRectF(self.width() / 2 - 240, 32, 480, 58)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(45, 60, 62, 190))
            painter.drawRoundedRect(box, 12, 12)
            painter.setPen(QColor(232, 238, 230))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(
                box.adjusted(10, 0, -10, 0), Qt.AlignCenter, "Your gaze pattern suggests drifting focus. Ready to refocus?"
            )
        painter.end()

    def _draw_click_marks(self, painter: QPainter, now: float) -> None:
        painter.setBrush(Qt.NoBrush)
        for x, y, stamp, used in self.click_marks:
            age = now - stamp
            if age > 0.8:
                continue
            alpha = int(170 * (1 - age / 0.8))
            color = QColor(125, 185, 160, alpha) if used else QColor(165, 165, 165, alpha)
            painter.setPen(QPen(color, 2.5))
            painter.drawEllipse(QPointF(x, y), 10 + 30 * age, 10 + 30 * age)

    def _density(self, now: float, decay_seconds: float) -> Optional[tuple[np.ndarray, float]]:
        """Recent gaze samples, weighted exp(-age / decay), binned into cells and blurred:
        D(c) = sum_i exp(-age_i / tau) G_sigma(c - y_i) (THEORY 6). Returns (D, sigma in cells)."""
        if not self.samples:
            return None
        cell = C.HEATMAP_CELL_PX
        grid_w, grid_h = max(1, math.ceil(self.width() / cell)), max(1, math.ceil(self.height() / cell))
        samples = list(self.samples)
        xs = np.clip((np.array([s.x for s in samples]) / cell).astype(int), 0, grid_w - 1)
        ys = np.clip((np.array([s.y for s in samples]) / cell).astype(int), 0, grid_h - 1)
        ages = now - np.array([s.timestamp for s in samples])
        density = np.zeros((grid_h, grid_w), np.float32)
        np.add.at(density, (ys, xs), np.exp(-np.maximum(ages, 0.0) / decay_seconds).astype(np.float32))
        radius = max(55.0 * self.pixel_scale, min(160.0 * self.pixel_scale, self.error_px * 2.2))
        sigma = max(1.0, radius / cell / 2.0)
        return cv2.GaussianBlur(density, (0, 0), sigma), sigma

    def _layer(self, rgba: np.ndarray) -> tuple[QImage, QRectF]:
        grid_h, grid_w = rgba.shape[:2]
        image = QImage(rgba.data, grid_w, grid_h, grid_w * 4, QImage.Format_RGBA8888).copy()
        cell = C.HEATMAP_CELL_PX
        return image, QRectF(0, 0, grid_w * cell, grid_h * cell)

    def _render_area(self, now: float) -> Optional[tuple[QImage, QRectF]]:
        """One soft contour of the recent gaze density, in a single pale colour, with no
        outline (THEORY 6). The area is where D is at least about half of its peak, with a
        feathered edge, so its shape follows where the gaze has been in the last second
        instead of jumping with each frame. It fades as the samples age."""
        found = self._density(now, C.AREA_DECAY_SECONDS)
        if found is None:
            return None
        density, sigma = found
        peak = float(density.max())
        strength = min(1.0, peak * 2.0 * math.pi * sigma**2 / C.AREA_FULL_SAMPLES)
        if strength < 0.02:
            return None
        low, high = C.AREA_CONTOUR
        t = np.clip((density / peak - low) / (high - low), 0.0, 1.0)
        shape = t * t * (3.0 - 2.0 * t)  # smoothstep: a soft edge, no line
        rgba = np.empty(density.shape + (4,), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = C.AREA_RGB
        rgba[..., 3] = (255.0 * self.opacity["area"] * strength * shape).astype(np.uint8)
        return self._layer(rgba)

    def _render_heatmap(self, now: float) -> Optional[tuple[QImage, QRectF]]:
        """Gaze density on a coarse grid, blurred, coloured, opacity capped (THEORY 6)."""
        found = self._density(now, 2.2)
        if found is None:
            return None
        density, sigma = found
        saturation = 15.0 / (2.0 * math.pi * sigma**2)  # ~0.5 s at one spot = full colour
        level = np.clip(density / saturation, 0.0, 1.0) ** 0.7
        if level.max() < 0.01:
            return None
        rgba = np.empty(level.shape + (4,), np.uint8)
        stops = [stop for stop, _ in C.HEATMAP_COLORS]
        for channel in range(3):
            rgba[..., channel] = np.interp(level, stops, [c[channel] for _, c in C.HEATMAP_COLORS])
        rgba[..., 3] = (255.0 * self.opacity["heatmap"] * level).astype(np.uint8)
        return self._layer(rgba)

    def _draw_vector_field(self, painter: QPainter, now: float) -> None:
        """Nadaraya-Watson average of recent gaze steps on a 12x7 grid (THEORY 6)."""
        if len(self.samples) < 2:
            return
        points = np.array([(s.x, s.y) for s in self.samples])
        stamps = np.array([s.timestamp for s in self.samples])
        steps = points[1:] - points[:-1]
        midpoints = (points[1:] + points[:-1]) / 2.0
        recency = np.exp(-np.maximum(now - stamps[1:], 0.0) / 2.5)
        columns, rows = 12, 7
        grid_x = (np.arange(columns) + 0.5) * self.width() / columns
        grid_y = (np.arange(rows) + 0.5) * self.height() / rows
        grid = np.stack(np.meshgrid(grid_x, grid_y), axis=-1).reshape(-1, 2)
        bandwidth = max(90.0 * self.pixel_scale, min(self.width(), self.height()) * 0.11)
        distance_sq = ((grid[:, None, :] - midpoints[None, :, :]) ** 2).sum(axis=2)
        kernel = np.exp(-distance_sq / (2 * bandwidth**2)) * recency[None, :]
        support = kernel.sum(axis=1)
        if support.max() <= 0:
            return
        velocity = (kernel @ steps) / np.maximum(support, 1e-12)[:, None]
        visibility = np.clip((support / support.max() - 0.15) / 0.35, 0.0, 1.0)
        max_arrow, head = 30.0 * self.pixel_scale, 7.0 * self.pixel_scale
        for (x, y), (dx, dy), seen in zip(grid, velocity, visibility):
            length = math.hypot(dx, dy)
            if seen <= 0 or length < 2.5:
                continue
            color = QColor(ARROW_COLOR)
            color.setAlpha(int(ARROW_COLOR.alpha() * seen))
            painter.setPen(QPen(color, 1.3))
            scale = min(max_arrow, length) / length
            end_x, end_y = x + dx * scale, y + dy * scale
            painter.drawLine(QPointF(x, y), QPointF(end_x, end_y))
            angle = math.atan2(dy, dx)
            for offset in (-0.5, 0.5):
                head_angle = angle + math.pi + offset
                painter.drawLine(
                    QPointF(end_x, end_y),
                    QPointF(end_x + head * math.cos(head_angle), end_y + head * math.sin(head_angle)),
                )
