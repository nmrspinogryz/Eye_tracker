"""Control panel and entry point. All processing lives in pipeline.GazePipeline."""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from typing import Optional

import numpy as np

from .camera import CameraWorker  # imports cv2 and mediapipe before PyQt5
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QCursor, QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import config as C
from .focus import Decision, FocusState
from .overlay import GazeSample, HeatmapOverlay
from .pipeline import ClickResult, GazePipeline
from .recording import SessionRecorder
from .representation import FEATURE_DIM, EyeObservation

VK_LBUTTON, VK_CONTROL, VK_MENU, VK_M = 0x01, 0x11, 0x12, 0x4D
FEATURE_LABELS = {
    "jumps": ("big jumps", "{:.0f}/min"),
    "away": ("away", "{:.0%}"),
    "fixation": ("fixation", "{:.2f}s"),
    "blinks": ("blinks", "{:.0f}/min"),
    "reading": ("along-line", "{:.0%}"),
}


def _key_down(code: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(code) & 0x8000)


class ControlPanel(QWidget):
    def __init__(self, overlay: HeatmapOverlay, camera_index: Optional[int] = None) -> None:
        super().__init__()
        self.overlay = overlay
        self.camera_index = camera_index
        overlay.screen_changed.connect(self._screen_changed)
        self.worker: Optional[CameraWorker] = None
        self.pipeline = GazePipeline(overlay.width(), overlay.height(), overlay.pixel_scale)
        self.mouse_was_down = False
        self.hotkey_was_down = False
        self.last_focus_sample = 0.0
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(100)
        # The overlay lets clicks through, so poll the mouse and hotkey system-wide.
        self.input_timer = QTimer(self)
        self.input_timer.timeout.connect(self._poll_input)
        self.input_timer.start(10)
        self._start_camera()

    # -- UI -------------------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.setWindowTitle("Local Gaze Heatmap")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.preview = QLabel("Camera preview")
        self.preview.setFixedSize(320, 180)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background: #20232a; color: white;")
        self.status = QLabel("Starting local webcam tracker…")
        self.status.setWordWrap(True)
        self.focus_label = QLabel("Focus: waiting for training clicks")
        self.focus_label.setWordWrap(True)
        self.reading_label = QLabel("")
        self.reading_label.setWordWrap(True)

        def button(text: str, slot) -> QPushButton:
            widget = QPushButton(text)
            widget.clicked.connect(slot)
            return widget

        self.reset_button = button("Reset training", self._reset_training)
        self.camera_button = button("Stop camera", self._toggle_camera)
        self.quit_button = button("Quit", QApplication.instance().quit)
        self.baseline_button = button("Learn my focus (2 min)", self._baseline_action)
        self.drift_button = button("I drifted  (Ctrl+Alt+M)", self._self_report)
        self.record_button = button("Record session", self._toggle_recording)
        self.prediction_box = QCheckBox("Show predicted next fixation")
        self.prediction_box.toggled.connect(lambda on: setattr(self.overlay, "show_prediction", on))

        layout = QVBoxLayout(self)
        layout.addWidget(self.preview)
        layout.addWidget(self.status)
        for widgets in ((self.reset_button, self.camera_button, self.quit_button),):
            row = QHBoxLayout()
            for widget in widgets:
                row.addWidget(widget)
            layout.addLayout(row)
        layout.addWidget(self.focus_label)
        layout.addWidget(self.reading_label)
        for widgets in ((self.baseline_button, self.drift_button), (self.record_button, self.prediction_box)):
            row = QHBoxLayout()
            for widget in widgets:
                row.addWidget(widget)
            layout.addLayout(row)
        note = QLabel(
            "Gaze patterns are a rough heuristic, not a measure of attention. "
            "Video is processed locally; recordings stay on this computer."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

    # -- camera ---------------------------------------------------------------------------
    def _start_camera(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.worker = CameraWorker(self.camera_index)
        self.worker.frame_ready.connect(self._show_frame)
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

    def _receive_observation(self, observation: EyeObservation) -> None:
        result = self.pipeline.observe(observation)
        if result.smooth is not None:
            x = float(np.clip(result.smooth[0], 0, self.overlay.width() - 1))
            y = float(np.clip(result.smooth[1], 0, self.overlay.height() - 1))
            self.overlay.samples.append(GazeSample(x, y, observation.timestamp))
        if result.events:
            target = self.pipeline.predicted_next_fixation()
            self.overlay.prediction = None if target is None else (float(target[0]), float(target[1]))

    # -- input ----------------------------------------------------------------------------
    def _poll_input(self) -> None:
        down = _key_down(VK_LBUTTON)
        if down and not self.mouse_was_down:
            self._on_click(time.monotonic(), QCursor.pos())
        self.mouse_was_down = down
        hotkey = _key_down(VK_CONTROL) and _key_down(VK_MENU) and _key_down(VK_M)
        if hotkey and not self.hotkey_was_down:
            self._self_report()
        self.hotkey_was_down = hotkey

    def _on_click(self, now: float, position: object) -> None:
        if self.worker is None or not self.worker.isRunning():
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
            mapper = self.pipeline.mapper
            self.overlay.error_px = mapper.error_px
            self.status.setText(
                f"Tracking. Learned from {len(self.pipeline.clicks)} clicks ({mapper.inliers} used, the rest "
                f"looked like clicks made without looking); typical error ~{mapper.error_px:.0f} px. "
                "Every click keeps refining it. After moving your seat a lot, Reset training."
            )
        else:
            self._show_training_status(result)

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
        if self.pipeline.recorder is not None:
            self.pipeline.recorder.event("screen", time.monotonic(), width=self.overlay.width(), height=self.overlay.height())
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
        self.overlay.prediction = None
        self.baseline_button.setText("Learn my focus (2 min)")
        self.focus_label.setText("Focus: waiting for training clicks")
        self.focus_label.setStyleSheet("")
        self.reading_label.setText("")
        self._show_training_status(ClickResult(used=True))

    # -- periodic updates (section 6) -------------------------------------------------------
    def _refresh(self) -> None:
        now = time.monotonic()
        self.overlay.update()
        if self.pipeline.trained and now - self.last_focus_sample >= C.FOCUS_SAMPLE_SECONDS:
            self.last_focus_sample = now
            self._update_focus(now)

    def _update_focus(self, now: float) -> None:
        self._show_reading()
        state = self.pipeline.tick(now)
        if state is None:
            self.focus_label.setText("Focus: measuring…")
            self.focus_label.setStyleSheet("")
            return
        self._show_focus(state)
        remaining = self.pipeline.baseline_remaining(now)
        if remaining is not None:
            if remaining > 0:
                self.baseline_button.setText(f"Learning… {remaining:.0f}s (click to cancel)")
            else:
                saved = self.pipeline.finish_baseline(now)
                self.baseline_button.setText("Learn my focus again (2 min)")
                self.status.setText(f"Focus baseline {'saved' if saved else 'set (could not save to disk)'}.")
            return
        if state.decision == Decision.REMIND:
            self.overlay.show_reminder()
            self.status.setText("Your gaze pattern has looked unfocused for a while; consider refocusing.")
        elif state.decision == Decision.CUE:
            point = self.pipeline.cue_point()
            if point is not None:
                self.overlay.show_cue(float(point[0]), float(point[1]))

    def _show_focus(self, state: FocusState) -> None:
        risk = state.risk if state.risk is not None else 0.0
        parts = []
        for name, (label, fmt) in FEATURE_LABELS.items():
            value = state.features.get(name)
            if value is not None:
                parts.append(f"{label} {fmt.format(math.exp(value) if name == 'fixation' else value)}")
        trend = ""
        if state.trend is not None and state.trend.seconds_to_threshold is not None and state.trend.t_statistic >= C.CUE_MIN_T:
            trend = f" · rising, threshold in ~{state.trend.seconds_to_threshold:.0f}s"
        source = "your baseline" if self.pipeline.focus.baseline.learned else "default baseline"
        self.focus_label.setText(
            f"Focus risk {risk:.2f} (threshold {C.RISK_THRESHOLD}){trend} · {source}\n" + " · ".join(parts)
        )
        high = risk >= C.RISK_THRESHOLD
        self.focus_label.setStyleSheet("color: #c05800; font-weight: bold;" if high else "color: #1a7f37;")

    def _show_reading(self) -> None:
        share = self.pipeline.reading.line_following()
        if share is None:
            self.reading_label.setText("Reading model: waiting for fixations…")
            return
        skill = self.pipeline.reading.skill()
        skill_text = "not enough reading yet" if skill is None else f"skill vs. staying put {skill:+.0%}"
        self.reading_label.setText(f"Reading model: {share:.0%} of moves along a line · next fixation: {skill_text}")

    # -- baseline, self-report, recording ---------------------------------------------------
    def _baseline_action(self) -> None:
        if self.pipeline.baseline_started is not None:
            self.pipeline.cancel_baseline()
            self.baseline_button.setText("Learn my focus (2 min)")
            self.status.setText("Focus learning cancelled.")
        elif not self.pipeline.trained:
            self.status.setText("Train the tracker with clicks first, then learn your focus baseline.")
        else:
            self.pipeline.start_baseline(time.monotonic())
            self.status.setText("Study normally and focused for 2 minutes. This sets your personal baseline.")

    def _self_report(self) -> None:
        self.pipeline.self_report(time.monotonic())
        self.status.setText(
            f"Noted: you drifted at {time.strftime('%H:%M:%S')}."
            + ("" if self.pipeline.recorder is not None else " Record a session to keep these for analysis.")
        )

    def _toggle_recording(self) -> None:
        if self.pipeline.recorder is not None:
            folder = self.pipeline.recorder.folder
            self.pipeline.recorder.close()
            self.pipeline.recorder = None
            self.record_button.setText("Record session")
            self.status.setText(f"Recording saved to {folder}. Analyse it with analyse.bat.")
            return
        try:
            self.pipeline.recorder = SessionRecorder(self.overlay.width(), self.overlay.height(), FEATURE_DIM)
        except OSError as exc:
            self.status.setText(f"Could not start recording: {exc}")
            return
        self.record_button.setText("Stop recording")
        self.status.setText(f"Recording to {self.pipeline.recorder.folder}")

    def closeEvent(self, event: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
        if self.pipeline.recorder is not None:
            self.pipeline.recorder.close()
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
