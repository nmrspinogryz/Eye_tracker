"""Control panel and entry point. All processing lives in pipeline.GazePipeline."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from typing import Optional

import numpy as np

from .camera import CameraWorker  # imports cv2 and mediapipe before PyQt5
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QCursor, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .. import config as C
from .calibration import CalibrationWindow
from ..core.focus import Decision
from .overlay import MARKERS, HeatmapOverlay
from ..core.pipeline import ClickResult, GazePipeline
from ..core.representation import EyeObservation

VK_LBUTTON = 0x01
EYE_VIEW_SCALE = 6


def _left_button_down() -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)


class CalibrationPrompt(QDialog):
    """Asks once at start-up whether to run the quick calibration. Not modal: the
    tracker keeps running, and closing the window counts as "Later"."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Quick calibration")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        title = QLabel("<b>Calibrate now?</b> It takes about a minute.")
        body = QLabel(
            "A dot steps across the screen: follow it with your eyes and keep your head still. "
            "This gives the best accuracy straight away.<br><br>"
            "If you skip it, the tracker learns from your clicks instead (it starts after about "
            "12 clicks spread over the screen). You can calibrate any time with <b>Quick calibration</b>."
        )
        body.setWordWrap(True)
        self.start_button = QPushButton("Calibrate now")
        self.start_button.setDefault(True)
        self.start_button.clicked.connect(self.accept)
        later = QPushButton("Later")
        later.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(later)
        buttons.addWidget(self.start_button)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(body)
        layout.addLayout(buttons)
        self.setFixedWidth(400)


class ControlPanel(QWidget):
    def __init__(self, overlay: HeatmapOverlay, camera_index: Optional[int] = None) -> None:
        super().__init__()
        self.overlay = overlay
        self.camera_index = camera_index
        overlay.screen_changed.connect(self._screen_changed)
        self.worker: Optional[CameraWorker] = None
        self.pipeline = GazePipeline(overlay.width(), overlay.height(), overlay.pixel_scale)
        self.mouse_was_down = False
        self.last_focus_sample = 0.0
        self.calibration: Optional[CalibrationWindow] = None
        self.offer_calibration = True  # ask once, when the eyes are first seen
        self.calibration_prompt: Optional[CalibrationPrompt] = None
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(100)
        # The overlay lets clicks through, so poll the mouse button system-wide.
        self.mouse_timer = QTimer(self)
        self.mouse_timer.timeout.connect(self._poll_mouse)
        self.mouse_timer.start(10)
        self._start_camera()

    # -- UI -------------------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.setWindowTitle("Local Gaze Heatmap")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.preview = QLabel("Camera preview")
        self.preview.setFixedSize(400, 225)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background: #20232a; color: white;")
        self.eyes = QLabel("Eye patches appear here")
        self.eyes.setFixedSize(400, 16 * EYE_VIEW_SCALE + 8)
        self.eyes.setAlignment(Qt.AlignCenter)
        self.eyes.setStyleSheet("background: #20232a; color: #aaa;")
        self.eyes.setToolTip("What the model sees: each eye aligned, normalised and weighted (left, right).")
        self.status = QLabel("Starting local webcam tracker…")
        self.status.setWordWrap(True)
        self.status.setFixedWidth(400)

        self.calibrate_button = QPushButton("Quick calibration")
        self.calibrate_button.clicked.connect(self._start_calibration)
        self.reset_button = QPushButton("Reset training")
        self.reset_button.clicked.connect(self._reset_training)
        self.camera_button = QPushButton("Stop camera")
        self.camera_button.clicked.connect(self._toggle_camera)
        self.quit_button = QPushButton("Quit")
        self.quit_button.clicked.connect(QApplication.instance().quit)
        buttons = QHBoxLayout()
        for widget in (self.calibrate_button, self.reset_button, self.camera_button, self.quit_button):
            buttons.addWidget(widget)

        self.marker_box = QComboBox()
        for key, label in MARKERS.items():
            self.marker_box.addItem(label, key)
        self.marker_box.setCurrentIndex(list(MARKERS).index(self.overlay.marker))
        self.marker_box.currentIndexChanged.connect(self._marker_changed)
        self.arrows_box = QCheckBox("Show arrows")
        self.arrows_box.setChecked(self.overlay.show_arrows)
        self.arrows_box.toggled.connect(self.overlay.set_show_arrows)
        display = QHBoxLayout()
        display.addWidget(QLabel("Gaze marker:"))
        display.addWidget(self.marker_box)
        display.addSpacing(12)
        display.addWidget(self.arrows_box)
        display.addStretch(1)

        low, high = C.OPACITY_RANGE
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(round(low * 100), round(high * 100))
        self.opacity_slider.setToolTip("How strongly the gaze marker is coloured: left is more see-through.")
        self.opacity_slider.valueChanged.connect(self._opacity_changed)
        self.opacity_label = QLabel()
        self.opacity_label.setFixedWidth(40)
        opacity = QHBoxLayout()
        opacity.addWidget(QLabel("Opacity:"))
        opacity.addWidget(self.opacity_slider, 1)
        opacity.addWidget(self.opacity_label)
        self._sync_opacity_slider()

        note = QLabel("Video is processed locally and never saved.")
        note.setStyleSheet("color: #777;")
        layout = QVBoxLayout(self)
        layout.addWidget(self.preview)
        layout.addWidget(self.eyes)
        layout.addWidget(self.status)
        layout.addStretch(1)
        layout.addLayout(display)
        layout.addLayout(opacity)
        layout.addLayout(buttons)
        layout.addWidget(note)
        self.status.setMinimumHeight(70)
        self.setFixedWidth(424)
        self.setMinimumHeight(672)  # room for every view, so the fixed-size ones never overlap

    # -- display settings ---------------------------------------------------------------
    def _marker_changed(self, _index: int) -> None:
        self.overlay.set_marker(self.marker_box.currentData())
        self._sync_opacity_slider()

    def _sync_opacity_slider(self) -> None:
        """Show the selected marker's opacity; there is nothing to adjust for None."""
        value = self.overlay.opacity.get(self.overlay.marker)
        self.opacity_slider.setEnabled(value is not None)
        if value is not None:
            self.opacity_slider.blockSignals(True)
            self.opacity_slider.setValue(round(value * 100))
            self.opacity_slider.blockSignals(False)
        self.opacity_label.setText(f"{round(value * 100)}%" if value is not None else "")

    def _opacity_changed(self, percent: int) -> None:
        self.overlay.set_opacity(percent / 100.0)
        self.opacity_label.setText(f"{percent}%")

    # -- camera ---------------------------------------------------------------------------
    def _start_camera(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.worker = CameraWorker(self.camera_index)
        self.worker.frame_ready.connect(self._show_frame)
        self.worker.eyes_ready.connect(self._show_eyes)
        self.worker.observation_ready.connect(self._receive_observation)
        self.worker.error_occurred.connect(self._camera_error)
        self.worker.start()
        self.camera_button.setText("Stop camera")
        if self.pipeline.trained:
            self.status.setText("Camera is on. Tracking resumed.")
        else:
            self._show_training_status(ClickResult(used=True))

    def _toggle_camera(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
            self.worker = None
            self.camera_button.setText("Start camera")
            self.status.setText("Camera stopped. Clicks are not used for training.")
        else:
            self._start_camera()

    def _camera_error(self, message: str) -> None:
        self.camera_button.setText("Start camera")
        self.status.setText(message)

    def _show_frame(self, image: QImage) -> None:
        self.preview.setPixmap(
            QPixmap.fromImage(image).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def _show_eyes(self, image: QImage) -> None:
        self.eyes.setPixmap(
            QPixmap.fromImage(image).scaled(
                image.width() * EYE_VIEW_SCALE, image.height() * EYE_VIEW_SCALE, Qt.KeepAspectRatio, Qt.FastTransformation
            )
        )

    def _receive_observation(self, observation: EyeObservation) -> None:
        result = self.pipeline.observe(observation)
        if self.offer_calibration and observation.features is not None and not self.pipeline.trained:
            self.offer_calibration = False
            self._ask_calibration()
        if result.smooth is not None:
            x = float(np.clip(result.smooth[0], 0, self.overlay.width() - 1))
            y = float(np.clip(result.smooth[1], 0, self.overlay.height() - 1))
            self.overlay.add_gaze(x, y, observation.timestamp)

    # -- click training -------------------------------------------------------------------
    def _poll_mouse(self) -> None:
        down = _left_button_down()
        if down and not self.mouse_was_down:
            self._on_click(time.monotonic(), QCursor.pos())
        self.mouse_was_down = down

    def _on_click(self, now: float, position: object) -> None:
        if self.worker is None or not self.worker.isRunning() or self.calibration is not None:
            return
        geometry = self.overlay.geometry()
        if not geometry.contains(position):
            return  # another monitor: the overlay only covers the primary display
        x, y = float(position.x() - geometry.left()), float(position.y() - geometry.top())
        result = self.pipeline.click(now, x, y)
        if result is None:
            return
        self.overlay.mark_click(x, y, used=result.used)
        if not result.used:
            return
        if result.error:
            self.status.setText(result.error)
        elif result.trained:
            self.overlay.error_px = self.pipeline.mapper.error_px
            self.status.setText(
                "Tracking. Keep using the computer normally: every click refines it. "
                "After moving your seat a lot, press Reset training."
            )
        else:
            self._show_training_status(result)

    # -- quick calibration (2.1b) -------------------------------------------------------------
    def _ask_calibration(self) -> None:
        """Offer the quick calibration once at start-up; it is optional."""
        prompt = CalibrationPrompt(self)
        prompt.accepted.connect(lambda: self._calibration_answer(True))
        prompt.rejected.connect(lambda: self._calibration_answer(False))
        self.calibration_prompt = prompt
        prompt.show()
        prompt.raise_()

    def _calibration_answer(self, accepted: bool) -> None:
        self.calibration_prompt = None
        if accepted:
            QTimer.singleShot(300, self._start_calibration)  # let the prompt close first
        else:
            self._show_training_status(ClickResult(used=True))

    def _start_calibration(self) -> None:
        if self.calibration is not None:
            return
        if self.calibration_prompt is not None:  # started from the button while the prompt was open
            self.calibration_prompt.blockSignals(True)  # closing it here is not a "Later"
            self.calibration_prompt.close()
            self.calibration_prompt = None
        if self.worker is None or not self.worker.isRunning():
            self.status.setText("Start the camera first.")
            return
        self.calibration = CalibrationWindow(self.overlay.geometry(), self.pipeline.recent_features)
        self.calibration.finished.connect(self._calibration_finished)
        self.calibration.cancelled.connect(self._calibration_cancelled)
        self.hide()  # keep the panel from covering targets
        self.calibration.show()
        self.calibration.raise_()
        self.calibration.activateWindow()

    def _calibration_finished(self, pairs: list) -> None:
        self.calibration = None
        self.show()
        total = C.CALIBRATION_GRID[0] * C.CALIBRATION_GRID[1]
        if not pairs:
            self.status.setText("Calibration got no eye frames (eyes not visible?). Try again, or train by clicking.")
            return
        result = self.pipeline.add_pairs(pairs, time.monotonic())
        if result.trained:
            mapper = self.pipeline.mapper
            self.overlay.error_px = mapper.error_px
            self.status.setText(
                f"Calibrated from {len(pairs)} of {total} targets (typical error ~{mapper.error_px:.0f} px). "
                "Clicking keeps refining it; run Quick calibration again after moving your seat."
            )
        elif result.error:
            self.status.setText(result.error)
        else:
            self._show_training_status(result)

    def _calibration_cancelled(self) -> None:
        self.calibration = None
        self.show()
        self.status.setText("Calibration cancelled. Train by clicking, or press Quick calibration.")

    def _show_training_status(self, result: ClickResult) -> None:
        count = len(self.pipeline.clicks)
        if count < C.MIN_TRAINING_CLICKS:
            self.status.setText(
                f"Training: {count}/{C.MIN_TRAINING_CLICKS} clicks. Use your computer normally and look "
                "at what you click; each left click teaches the tracker where you are looking."
            )
            return
        missing = []
        if result.spread[0] < C.MIN_CLICK_SPREAD[0]:
            missing.append("further left and right")
        if result.spread[1] < C.MIN_CLICK_SPREAD[1]:
            missing.append("higher and lower")
        self.status.setText(
            f"Training: {count} clicks, but they are bunched together. "
            f"Click on a few things {' and '.join(missing)} on the screen."
        )

    def _screen_changed(self) -> None:
        had_training = len(self.pipeline.clicks) > 0
        self.pipeline.set_screen(self.overlay.width(), self.overlay.height(), self.overlay.pixel_scale)
        self._after_reset()
        if had_training:
            self.status.setText(
                f"Screen changed to {self.overlay.width()}x{self.overlay.height()}, so training restarted. "
                + self.status.text()
            )

    def _reset_training(self) -> None:
        self.pipeline.reset_training()
        self._after_reset()

    def _after_reset(self) -> None:
        self.overlay.samples.clear()
        self._show_training_status(ClickResult(used=True))

    # -- periodic updates (section 5) -------------------------------------------------------
    def _refresh(self) -> None:
        now = time.monotonic()
        self.overlay.update()
        if self.pipeline.trained and now - self.last_focus_sample >= C.FOCUS_SAMPLE_SECONDS:
            self.last_focus_sample = now
            self._update_focus(now)

    def _update_focus(self, now: float) -> None:
        state = self.pipeline.tick(now)
        if state is not None and state.decision == Decision.REMIND:
            self.overlay.show_reminder()
            self.status.setText("Your gaze pattern has looked unfocused for a while; consider refocusing.")

    def closeEvent(self, event: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
        self.overlay.close()
        event.accept()


def main() -> int:
    if sys.platform != "win32":
        print("This prototype's click-through desktop overlay currently requires Windows.")
        return 1
    parser = argparse.ArgumentParser(description="Local webcam gaze heatmap and focus helper.")
    parser.add_argument("--camera", type=int, default=None, help="webcam number (default: first colour webcam)")
    args = parser.parse_args()
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    overlay = HeatmapOverlay()
    panel = ControlPanel(overlay, camera_index=args.camera)
    overlay.show()
    panel.show()
    return app.exec_()
