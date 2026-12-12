"""A local, approximate webcam gaze tracker with a click-through desktop overlay."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from PyQt5.QtCore import QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
    from PyQt5.QtGui import QColor, QCursor, QFont, QImage, QPainter, QPen, QPixmap
    from PyQt5.QtWidgets import (
        QApplication,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install the packages with: "
        "python -m pip install -r requirements.txt"
    ) from exc


HISTORY_SECONDS = 5.0

# --- Overlay appearance (adjust to taste) ---------------------------------------
# Highest opacity the heatmap ever reaches (0-1), however long you look at a spot.
HEATMAP_MAX_OPACITY = 0.25
# Calm, low-saturation colours from faint to hot: muted teal, sage, soft sand.
HEATMAP_COLORS = (
    (0.0, (110, 170, 190)),
    (0.55, (125, 185, 160)),
    (1.0, (215, 200, 150)),
)
ARROW_COLOR = QColor(205, 225, 215, 80)
HEATMAP_CELL_PX = 8  # heatmap resolution: one density cell per this many pixels
# Pixel-based settings were tuned on a 1920x1080 screen and scale with yours.
REFERENCE_DIAGONAL = math.hypot(1920, 1080)
# Click training: when you click, you are almost always looking at the cursor,
# so each left click pairs the eye features from just before it with the
# cursor position. The eyes land on a target slightly before the click.
CLICK_EYE_WINDOW_SECONDS = 0.35
MIN_CLICK_INTERVAL_SECONDS = 0.25  # double-clicks count once
MIN_TRAINING_CLICKS = 12
MAX_TRAINING_CLICKS = 200
# Older clicks count for less, so the model follows you if you shift or the light
# changes: a click this many clicks old has half the weight of the newest one.
CLICK_HALF_LIFE = 40
# Clicks must cover this share of the screen width / height before predicting.
# The kernel model cannot extrapolate: it only knows regions you have clicked in.
MIN_CLICK_SPREAD = (0.4, 0.3)
# Lid gap / eye width (in pixels) below this is treated as a blink and the frame is skipped.
MIN_EYE_OPENNESS = 0.14
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
BASELINE_SECONDS = 120.0
SETTINGS_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "GazeTracker"
VK_LBUTTON = 0x01


# Eye patches: each eye is cropped from the camera frame, rotated level and
# scaled using its two corner landmarks, so the same gaze gives the same patch
# even if your head tilts or you lean in. The patch spans PATCH_SPAN eye widths.
PATCH_W, PATCH_H = 32, 16
PATCH_SPAN = 1.6


def _eye_opening_weights() -> np.ndarray:
    """Weight map that emphasises the eye opening, where the iris moves.

    It is fixed on the eye (between the corners), not on the iris itself: if it
    followed the iris, the iris would always sit at the peak and the position
    information that carries the gaze would cancel out. Corners and lids keep
    some weight (lid shape helps with up/down gaze); skin and brows get little.
    """
    u = np.arange(PATCH_W) - (PATCH_W - 1) / 2.0
    v = np.arange(PATCH_H) - (PATCH_H - 1) / 2.0
    sigma_u = 0.22 * PATCH_W  # eye corners sit at about +-0.31 * PATCH_W
    sigma_v = 0.30 * PATCH_H
    return np.exp(-0.5 * ((u[None, :] / sigma_u) ** 2 + (v[:, None] / sigma_v) ** 2))


EYE_WEIGHTS = _eye_opening_weights()
EYE_WEIGHTS_SQRT = np.sqrt(EYE_WEIGHTS)


def normalise_patch(patch: np.ndarray) -> np.ndarray:
    """Brightness- and contrast-normalise a grey patch, then apply the weight map.

    The weighted mean and spread are removed, so lighting changes matter less.
    Multiplying by sqrt(weight) makes the squared distance between two patches
    sum(weight * difference^2): pixels in the eye opening count most.
    """
    patch = patch.astype(np.float32)
    total = EYE_WEIGHTS.sum()
    mean = float((EYE_WEIGHTS * patch).sum() / total)
    spread = math.sqrt(float((EYE_WEIGHTS * (patch - mean) ** 2).sum() / total)) + 1e-6
    return (EYE_WEIGHTS_SQRT * (patch - mean) / spread).astype(np.float32).ravel()


def crop_eye(gray: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray) -> np.ndarray:
    """Aligned PATCH_W x PATCH_H grey crop of one eye, given its corners in pixels."""
    if corner_b[0] < corner_a[0]:
        corner_a, corner_b = corner_b, corner_a  # keep the patch upright
    centre = (corner_a + corner_b) / 2.0
    dx, dy = corner_b - corner_a
    eye_width = math.hypot(dx, dy)
    cos, sin = dx / eye_width, dy / eye_width
    # Render at 2x and shrink with area averaging, to avoid aliasing.
    out_w, out_h = 2 * PATCH_W, 2 * PATCH_H
    scale = out_w / (PATCH_SPAN * eye_width)  # output pixels per frame pixel
    # Frame -> patch: rotate by -angle about the eye centre, scale, centre in output.
    matrix = np.array(
        [
            [scale * cos, scale * sin, out_w / 2 - scale * (cos * centre[0] + sin * centre[1])],
            [-scale * sin, scale * cos, out_h / 2 - scale * (-sin * centre[0] + cos * centre[1])],
        ]
    )
    big = cv2.warpAffine(
        gray, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.resize(big, (PATCH_W, PATCH_H), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class GazeSample:
    x: float
    y: float
    timestamp: float


class GazeMapper:
    """Kernel ridge regression from eye-patch pixels to screen pixels.

    Every training click stores the eye-patch vector seen just before it. A new
    frame is compared with each of them through an RBF kernel
        K(a, b) = exp(-|a - b|^2 / (2 h^2))
    which implicitly embeds the patches in a very high-dimensional space; the
    prediction is a learned, similarity-weighted blend of the click positions:
        s(x) = b + sum_i alpha_i K(x, x_i),   alpha = (K + lambda W^-1)^-1 (S - b)
    The kernel width h and penalty lambda are re-chosen after every click by
    exact leave-one-out error, and clicks made without looking are dropped.
    """

    BANDWIDTH_FACTORS = (0.5, 0.75, 1.0, 1.5)  # times the median distance between clicks
    RIDGES = (0.003, 0.01, 0.03, 0.1)
    # A frame further from every training frame than this many times the typical
    # spacing between training frames looks like nothing seen while clicking (e.g.
    # looking away), so no estimate is made.
    NOVELTY_FACTOR = 10.0

    def __init__(self) -> None:
        self.weights: Optional[np.ndarray] = None  # alpha, (n, 2)
        self.error_px = 40.0
        self.inliers = 0
        self.bandwidth = 1.0
        self.ridge = 0.01
        self._train = np.zeros((0, 0), dtype=np.float32)
        self._novelty_d2 = math.inf
        # Screen size relative to 1920x1080; scales the pixel thresholds below.
        self.pixel_scale = 1.0
        self._offset = np.zeros(2)

    @staticmethod
    def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2.0 * a @ b.T
        return np.maximum(d2, 0.0)

    @staticmethod
    def _factor(d2: np.ndarray, weight: np.ndarray, bandwidth: float) -> tuple:
        """Eigendecompose the weight-scaled kernel once per kernel width.

        The system is A = K + lambda * D with D = diag(max(w) / w), so a
        low-weight click may sit further from the fit. With r = D^(-1/2):
        A^-1 = R (M + lambda I)^-1 R, where M = R K R = Q diag(eig) Q^T, so
        every lambda then costs only O(n^2) instead of a fresh inversion.
        """
        kernel = np.exp(-d2 / (2.0 * bandwidth**2))
        r = np.sqrt(weight / weight.max())
        eigenvalues, q = np.linalg.eigh(r[:, None] * kernel * r[None, :])
        return r, q, np.maximum(eigenvalues, 0.0)

    @staticmethod
    def _solve_factored(
        factor: tuple, targets: np.ndarray, weight: np.ndarray, ridge: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return alpha, offset and the leave-one-out residuals (prediction - target)."""
        r, q, eigenvalues = factor
        offset = weight @ targets / weight.sum()
        shrink = 1.0 / (eigenvalues + ridge)
        alpha = r[:, None] * (q @ (shrink[:, None] * (q.T @ (r[:, None] * (targets - offset)))))
        inverse_diagonal = r**2 * ((q**2) @ shrink)
        # Exact leave-one-out residual of a kernel ridge fit: alpha_i / (A^-1)_ii.
        loo = -alpha / inverse_diagonal[:, None]
        return alpha, offset, loo

    def _solve(
        self, d2: np.ndarray, targets: np.ndarray, weight: np.ndarray, bandwidth: float, ridge: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._solve_factored(self._factor(d2, weight, bandwidth), targets, weight, ridge)

    def fit(self, features: np.ndarray, targets: np.ndarray, weight: np.ndarray) -> None:
        """features: (n, d) eye-patch vectors; targets: (n, 2) screen pixels; weight: (n,)."""
        features = features.astype(np.float64)
        d2_all = self._squared_distances(features, features)
        off_diagonal = d2_all[~np.eye(len(features), dtype=bool)]
        median_distance = math.sqrt(max(float(np.median(off_diagonal)), 1e-12))

        def best_parameters(keep: np.ndarray) -> tuple[float, float]:
            d2 = d2_all[np.ix_(keep, keep)]
            scores = {}
            for width_factor in self.BANDWIDTH_FACTORS:
                bandwidth = width_factor * median_distance
                factor = self._factor(d2, weight[keep], bandwidth)
                for ridge in self.RIDGES:
                    _, _, loo = self._solve_factored(factor, targets[keep], weight[keep], ridge)
                    # Median, so a few no-look clicks do not drive the choice.
                    scores[(bandwidth, ridge)] = float(np.median(np.linalg.norm(loo, axis=1)))
            return min(scores, key=scores.get)

        def errors_for(keep: np.ndarray, bandwidth: float, ridge: float) -> np.ndarray:
            """Held-out error of every click: leave-one-out for kept ones, plain
            prediction for dropped ones (they were not in the fit anyway)."""
            alpha, offset, loo = self._solve(
                d2_all[np.ix_(keep, keep)], targets[keep], weight[keep], bandwidth, ridge
            )
            errors = np.empty(len(features))
            errors[keep] = np.linalg.norm(loo, axis=1)
            if (~keep).any():
                kernel = np.exp(-d2_all[np.ix_(~keep, keep)] / (2.0 * bandwidth**2))
                errors[~keep] = np.linalg.norm(kernel @ alpha + offset - targets[~keep], axis=1)
            return errors

        keep = np.ones(len(features), dtype=bool)
        bandwidth, ridge = best_parameters(keep)
        # Clicks far off the consensus were probably made without looking. Repeat,
        # because those clicks also skew the first fit that judges them.
        for _ in range(3):
            errors = errors_for(keep, bandwidth, ridge)
            # Generous, because genuine clicks near the screen edges have large
            # held-out errors too (no neighbours beyond them); no-look clicks
            # typically miss by several hundred pixels.
            floor = 150.0 * self.pixel_scale
            new_keep = errors <= max(4.0 * float(np.median(errors[keep])), floor)
            if new_keep.sum() < 6 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        bandwidth, ridge = best_parameters(keep)
        alpha, offset, loo = self._solve(
            d2_all[np.ix_(keep, keep)], targets[keep], weight[keep], bandwidth, ridge
        )
        if not np.all(np.isfinite(alpha)):
            raise ValueError("Training was unstable. Keep clicking; check the lighting.")

        self._train = features[keep]
        nearest = d2_all[np.ix_(keep, keep)] + np.diag(np.full(int(keep.sum()), np.inf))
        self._novelty_d2 = self.NOVELTY_FACTOR * float(np.median(nearest.min(axis=1)))
        self.weights, self._offset = alpha, offset
        self.bandwidth, self.ridge = bandwidth, ridge
        self.inliers = int(keep.sum())
        # Leave-one-out error is an honest estimate: each click is judged by a
        # model that never saw it.
        self.error_px = max(
            35.0 * self.pixel_scale, 1.5 * float(np.median(np.linalg.norm(loo, axis=1)))
        )

    def predict(
        self, features: np.ndarray, width: int, height: int, clip: bool = True
    ) -> Optional[tuple[float, float]]:
        """Screen position, or None if the frame resembles no training frame."""
        if self.weights is None:
            raise RuntimeError("Train the tracker before estimating gaze.")
        d2 = self._squared_distances(features[None, :].astype(np.float64), self._train)[0]
        if d2.min() > self._novelty_d2:
            return None
        kernel = np.exp(-d2 / (2.0 * self.bandwidth**2))
        x, y = kernel @ self.weights + self._offset
        if not clip:
            return float(x), float(y)
        return (
            float(np.clip(x, 0, width - 1)),
            float(np.clip(y, 0, height - 1)),
        )


class OneEuroFilter:
    """Adaptive low-pass filter: heavy smoothing when gaze is still, fast response on jumps."""

    def __init__(self, min_cutoff: float = 0.6, beta: float = 0.004, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self.prev: Optional[np.ndarray] = None
        self.prev_deriv = np.zeros(2)
        self.prev_time = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        value = np.array([x, y])
        dt = timestamp - self.prev_time
        if self.prev is None or dt <= 0 or dt > 0.5:
            self.prev, self.prev_deriv, self.prev_time = value, np.zeros(2), timestamp
            return x, y
        deriv = (value - self.prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        deriv = a_d * deriv + (1 - a_d) * self.prev_deriv
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(deriv))
        a = self._alpha(cutoff, dt)
        filtered = a * value + (1 - a) * self.prev
        self.prev, self.prev_deriv, self.prev_time = filtered, deriv, timestamp
        return float(filtered[0]), float(filtered[1])


class CameraWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    features_ready = pyqtSignal(object, float)
    error_occurred = pyqtSignal(str)

    def __init__(self, camera_index: Optional[int] = None) -> None:
        super().__init__()
        self._running = True
        self.camera_index = camera_index  # None: pick automatically

    @staticmethod
    def _try_camera(index: int, backend: int) -> Optional[tuple[object, bool]]:
        """Open a camera and read a test frame. Returns (camera, looks_like_colour)."""
        camera = cv2.VideoCapture(index, backend)
        if not camera.isOpened():
            camera.release()
            return None
        # More pixels across the eyes gives better patches; MJPG keeps the frame rate
        # up. Cameras that cannot do this simply keep their own resolution.
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        for _ in range(10):  # some cameras return a few empty frames on start-up
            ok, frame = camera.read()
            if ok and frame is not None and frame.size and float(frame.std()) > 2.0:
                # Infrared face-login cameras give grey images: all channels equal.
                colour = frame.ndim == 3 and float(
                    np.abs(frame[..., 0].astype(int) - frame[..., 2].astype(int)).mean()
                ) > 2.0
                return camera, colour
        camera.release()
        return None

    def _open_camera(self) -> Optional[object]:
        """The requested camera, or the first working colour webcam found."""
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        if self.camera_index is not None:
            for backend in backends:
                found = self._try_camera(self.camera_index, backend)
                if found:
                    return found[0]
            return None
        fallback = None
        for index in range(5):
            for backend in backends:
                found = self._try_camera(index, backend)
                if not found:
                    continue
                camera, colour = found
                if colour:
                    if fallback is not None:
                        fallback.release()
                    return camera
                if fallback is None:
                    fallback = camera  # grey (IR?) camera: use only if nothing better
                else:
                    camera.release()
                break  # this index works; no need to try other backends
        return fallback

    @staticmethod
    def _eye_features(landmarks: object, gray: np.ndarray) -> Optional[np.ndarray]:
        """Both eyes' weighted patches as one vector, or None during a blink.

        The landmarks only locate and align the eyes; the features are pixels.
        """
        frame_h, frame_w = gray.shape[:2]

        def point(index: int) -> np.ndarray:
            landmark = landmarks[index]
            return np.array([landmark.x * frame_w, landmark.y * frame_h])

        patches = []
        for corners, lids in (((33, 133), (159, 145)), ((362, 263), (386, 374))):
            corner_a, corner_b = point(corners[0]), point(corners[1])
            eye_width = float(np.linalg.norm(corner_b - corner_a))
            lid_gap = float(np.linalg.norm(point(lids[1]) - point(lids[0])))
            if eye_width < 8 or lid_gap / eye_width < MIN_EYE_OPENNESS:
                return None  # eye too small in the frame, or closed (blink)
            patches.append(normalise_patch(crop_eye(gray, corner_a, corner_b)))
        return np.concatenate(patches)

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        camera = self._open_camera()
        if camera is None:
            which = "" if self.camera_index is None else f" {self.camera_index}"
            self.error_occurred.emit(
                f"Could not open webcam{which}. Check that it is connected, not used by "
                "another app, and allowed under Windows Settings > Privacy > Camera."
            )
            return

        try:
            with mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            ) as face_mesh:
                while self._running:
                    ok, frame = camera.read()
                    if not ok:
                        self.error_occurred.emit("The webcam stopped returning frames.")
                        break

                    frame = cv2.flip(frame, 1)
                    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if result.multi_face_landmarks:
                        landmarks = result.multi_face_landmarks[0].landmark
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        features = self._eye_features(landmarks, gray)
                        if features is not None:
                            self.features_ready.emit(features, time.monotonic())

                    preview = cv2.resize(frame, (320, 180))
                    preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                    image = QImage(
                        preview.data,
                        preview.shape[1],
                        preview.shape[0],
                        preview.strides[0],
                        QImage.Format_RGB888,
                    ).copy()
                    self.frame_ready.emit(image)
        except Exception as exc:
            self.error_occurred.emit(f"Camera processing failed: {exc}")
        finally:
            camera.release()


@dataclass(frozen=True)
class FocusMetrics:
    jumps_per_min: float  # large gaze jumps, not counting reading line returns
    away_fraction: float  # share of the window with eyes unseen or gaze off screen


class FocusMonitor:
    """Measures how restless the gaze is, independent of calibration offset.

    Only relative movement is used: a constant offset in the gaze estimate does
    not change the distance between consecutive fixations. Reading is not smooth
    (eyes hop along a line, then sweep back), so small hops and line returns are
    ignored; what counts is large jumps around the screen and time looking away.
    This is a heuristic about gaze movement, not a measure of attention.
    """

    WINDOW_SECONDS = 30.0
    MIN_SPAN_SECONDS = 10.0
    EYES_MISSING_SECONDS = 0.6  # longer than a blink
    LARGE_JUMP_FRACTION = 0.25  # of the screen diagonal
    DEFAULT_JUMP_LIMIT = 12.0  # per minute
    DEFAULT_AWAY_LIMIT = 0.35
    SUSTAIN_SECONDS = 15.0
    REMINDER_COOLDOWN_SECONDS = 120.0
    # Per-user settings folder, writable even if the program folder is not.
    BASELINE_FILE = SETTINGS_DIR / "focus_baseline.json"
    OLD_BASELINE_FILE = Path(__file__).with_name("focus_baseline.json")  # earlier versions

    def __init__(self) -> None:
        self.jump_limit = self.DEFAULT_JUMP_LIMIT
        self.away_limit = self.DEFAULT_AWAY_LIMIT
        self.has_baseline = False
        self._load_baseline()
        self.width, self.height, self.noise_px = 1920, 1080, 40.0
        self.last_reminder = -math.inf
        self.reset()

    def reset(self) -> None:
        self.jumps: deque[float] = deque()  # timestamps of large jumps
        self.away: deque[tuple[float, float]] = deque()  # (timestamp, seconds away)
        self.started: Optional[float] = None
        self.last_time: Optional[float] = None
        self.fixation: Optional[np.ndarray] = None
        self.fixation_count = 0
        self.pending: Optional[np.ndarray] = None
        self.restless_since: Optional[float] = None

    def configure(self, width: int, height: int, noise_px: float) -> None:
        self.width, self.height, self.noise_px = width, height, noise_px
        self.reset()

    def set_noise(self, noise_px: float) -> None:
        """Update the tracker noise estimate after a refit, keeping the history."""
        self.noise_px = noise_px

    def add(self, x: float, y: float, timestamp: float) -> None:
        """Feed one unclipped, smoothed gaze estimate."""
        if self.started is None:
            self.started = timestamp
        if self.last_time is not None:
            dt = timestamp - self.last_time
            on_screen = (
                -0.1 * self.width <= x <= 1.1 * self.width
                and -0.1 * self.height <= y <= 1.1 * self.height
            )
            if dt > self.EYES_MISSING_SECONDS or not on_screen:
                self.away.append((timestamp, dt))
            if not on_screen:
                self.fixation, self.pending = None, None
                self.last_time = timestamp
                return
        self.last_time = timestamp
        self._track_fixation(np.array([x, y]), timestamp)

    def _track_fixation(self, point: np.ndarray, timestamp: float) -> None:
        diagonal = math.hypot(self.width, self.height)
        # Movement smaller than the tracker's own noise is not a real jump.
        radius = max(2.5 * self.noise_px, 0.035 * diagonal)
        if self.fixation is None:
            self.fixation, self.fixation_count, self.pending = point, 1, None
            return
        if np.linalg.norm(point - self.fixation) <= radius:
            self.pending = None
            self.fixation_count += 1
            weight = max(1.0 / self.fixation_count, 0.1)
            self.fixation = (1 - weight) * self.fixation + weight * point
            return
        # Outside the fixation: confirm with a second nearby sample, so one noisy
        # frame cannot register as a jump.
        if self.pending is None or np.linalg.norm(point - self.pending) > radius:
            self.pending = point
            return
        landing = (self.pending + point) / 2
        dx, dy = landing - self.fixation
        return_sweep = dx < -0.15 * self.width and abs(dy) < 0.08 * self.height
        if math.hypot(dx, dy) > self.LARGE_JUMP_FRACTION * diagonal and not return_sweep:
            self.jumps.append(timestamp)
        self.fixation, self.fixation_count, self.pending = landing, 2, None

    def metrics(self, now: float) -> Optional[FocusMetrics]:
        if self.started is None or self.last_time is None:
            return None
        cutoff = now - self.WINDOW_SECONDS
        while self.jumps and self.jumps[0] < cutoff:
            self.jumps.popleft()
        while self.away and self.away[0][0] < cutoff:
            self.away.popleft()
        span = min(self.WINDOW_SECONDS, now - self.started)
        if span < self.MIN_SPAN_SECONDS:
            return None
        away = sum(seconds for _, seconds in self.away)
        if now - self.last_time > self.EYES_MISSING_SECONDS:  # eyes missing right now
            away += now - self.last_time
        return FocusMetrics(len(self.jumps) * 60.0 / span, min(1.0, away / span))

    def is_restless(self, metrics: FocusMetrics) -> bool:
        return metrics.jumps_per_min > self.jump_limit or metrics.away_fraction > self.away_limit

    def should_remind(self, metrics: Optional[FocusMetrics], now: float) -> bool:
        if metrics is None or not self.is_restless(metrics):
            self.restless_since = None
            return False
        if self.restless_since is None:
            self.restless_since = now
        if (
            now - self.restless_since >= self.SUSTAIN_SECONDS
            and now - self.last_reminder >= self.REMINDER_COOLDOWN_SECONDS
        ):
            self.last_reminder = now
            # Start measuring afresh, so refocusing is credited straight away instead
            # of the old restless stretch lingering in the 30 s window.
            self.jumps.clear()
            self.away.clear()
            self.started = now
            self.restless_since = None
            return True
        return False

    def learn_baseline(self, history: list[FocusMetrics]) -> bool:
        """Set limits from metrics recorded while the user studied normally.

        Returns whether they could be saved for next time.
        """
        jumps = np.percentile([m.jumps_per_min for m in history], 90)
        away = np.percentile([m.away_fraction for m in history], 90)
        # Well above your own focused level, so ordinary variation does not trigger.
        self.jump_limit = float(max(1.5 * jumps, jumps + 4.0))
        self.away_limit = float(min(0.9, max(away + 0.15, 0.2)))
        self.has_baseline = True
        try:
            self.BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
            self.BASELINE_FILE.write_text(
                json.dumps({"jump_limit": self.jump_limit, "away_limit": self.away_limit}, indent=2)
            )
            return True
        except OSError:
            return False  # still used for this session

    def _load_baseline(self) -> None:
        source = self.BASELINE_FILE if self.BASELINE_FILE.exists() else self.OLD_BASELINE_FILE
        try:
            saved = json.loads(source.read_text())
            self.jump_limit = float(saved["jump_limit"])
            self.away_limit = float(saved["away_limit"])
            self.has_baseline = True
        except (OSError, ValueError, KeyError, TypeError):
            pass


class HeatmapOverlay(QWidget):
    """Click-through, translucent layer over the primary screen.

    It follows the primary screen: if the resolution, scaling or primary monitor
    changes, it resizes itself and emits screen_changed.
    """

    screen_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.samples: deque[GazeSample] = deque()
        # (x, y, time, used): brief feedback ring at each training click.
        self.click_marks: deque[tuple[float, float, float, bool]] = deque(maxlen=20)
        self.reminder_until = 0.0
        self.error_px = 40.0
        self._screen: Optional[object] = None
        app = QApplication.instance()
        app.primaryScreenChanged.connect(lambda _screen: self._follow_primary_screen())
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
        """Screen size relative to a 1920x1080 display, for pixel-based settings."""
        return math.hypot(self.width(), self.height()) / REFERENCE_DIAGONAL

    def mark_click(self, x: float, y: float, used: bool) -> None:
        self.click_marks.append((x, y, time.monotonic(), used))
        self.update()

    def show_reminder(self) -> None:
        self.reminder_until = time.monotonic() + 5.0
        self.update()
        QApplication.beep()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        now = time.monotonic()
        while self.samples and now - self.samples[0].timestamp > HISTORY_SECONDS:
            self.samples.popleft()

        heatmap = self._render_heatmap(now)
        if heatmap is not None:
            image, covered = heatmap
            painter.drawImage(covered, image)

        self._draw_vector_field(painter, now)
        # Expanding, fading ring at recent clicks: sage = learned from, grey = skipped
        # (eyes not visible at that moment).
        painter.setBrush(Qt.NoBrush)
        for x, y, stamp, used in self.click_marks:
            age = now - stamp
            if age > 0.8:
                continue
            alpha = int(170 * (1 - age / 0.8))
            color = QColor(125, 185, 160, alpha) if used else QColor(165, 165, 165, alpha)
            painter.setPen(QPen(color, 2.5))
            painter.drawEllipse(QPointF(x, y), 10 + 30 * age, 10 + 30 * age)

        if now < self.reminder_until:
            box = QRectF(self.width() / 2 - 220, 32, 440, 58)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(45, 60, 62, 190))
            painter.drawRoundedRect(box, 12, 12)
            painter.setPen(QColor(232, 238, 230))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(
                box.adjusted(10, 0, -10, 0),
                Qt.AlignCenter,
                "Your gaze has been moving around. Ready to refocus?",
            )

        painter.end()

    def _render_heatmap(self, now: float) -> Optional[tuple[QImage, QRectF]]:
        """Gaze density as a small translucent image, scaled up when drawn.

        Samples are summed into a coarse grid and blurred, then coloured with a
        capped opacity: however long you look at one place, the heatmap never
        gets more opaque than HEATMAP_MAX_OPACITY, so text underneath stays readable.
        """
        if not self.samples:
            return None
        cell = HEATMAP_CELL_PX
        grid_w = max(1, math.ceil(self.width() / cell))
        grid_h = max(1, math.ceil(self.height() / cell))
        samples = list(self.samples)
        xs = np.clip((np.array([s.x for s in samples]) / cell).astype(int), 0, grid_w - 1)
        ys = np.clip((np.array([s.y for s in samples]) / cell).astype(int), 0, grid_h - 1)
        ages = now - np.array([s.timestamp for s in samples])
        density = np.zeros((grid_h, grid_w), np.float32)
        np.add.at(density, (ys, xs), np.exp(-np.maximum(ages, 0.0) / 2.2).astype(np.float32))

        radius = max(55.0 * self.pixel_scale, min(160.0 * self.pixel_scale, self.error_px * 2.2))
        sigma = max(1.0, radius / cell / 2.0)
        density = cv2.GaussianBlur(density, (0, 0), sigma)
        # Full colour after about half a second of looking at one spot (at ~30 fps).
        saturation = 15.0 / (2.0 * math.pi * sigma**2)
        level = np.clip(density / saturation, 0.0, 1.0) ** 0.7
        if level.max() < 0.01:
            return None

        rgba = np.empty((grid_h, grid_w, 4), np.uint8)
        stops = [stop for stop, _ in HEATMAP_COLORS]
        for channel in range(3):
            rgba[..., channel] = np.interp(level, stops, [c[channel] for _, c in HEATMAP_COLORS])
        rgba[..., 3] = (255.0 * HEATMAP_MAX_OPACITY * level).astype(np.uint8)
        image = QImage(rgba.data, grid_w, grid_h, grid_w * 4, QImage.Format_RGBA8888).copy()
        return image, QRectF(0, 0, grid_w * cell, grid_h * cell)

    def _draw_vector_field(self, painter: QPainter, now: float) -> None:
        """Arrows showing recent gaze movement, only where you have been looking.

        Each grid point averages nearby gaze steps (kernel regression):
        v = sum(K_i * step_i) / sum(K_i), K_i = exp(-d_i^2 / 2h^2) * exp(-age_i / 2.5 s).
        Points with little nearby gaze (small sum(K_i)) get no arrow, and arrows
        fade out towards the edge of the looked-at area, so the rest of the screen
        stays clean.
        """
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
        # Visibility: none below 15% of the best-supported point, full from 50%.
        visibility = np.clip((support / support.max() - 0.15) / 0.35, 0.0, 1.0)

        max_arrow = 30.0 * self.pixel_scale
        head = 7.0 * self.pixel_scale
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
            for offset in (-0.5, 0.5):  # head strokes 29 degrees either side, pointing back
                head_angle = angle + math.pi + offset
                painter.drawLine(
                    QPointF(end_x, end_y),
                    QPointF(end_x + head * math.cos(head_angle), end_y + head * math.sin(head_angle)),
                )


class ControlPanel(QWidget):
    def __init__(self, overlay: HeatmapOverlay, camera_index: Optional[int] = None) -> None:
        super().__init__()
        self.overlay = overlay
        self.camera_index = camera_index
        overlay.screen_changed.connect(self._screen_changed)
        self.mapper = GazeMapper()
        self.worker: Optional[CameraWorker] = None
        self.samples: deque[GazeSample] = deque()
        # Eye features from the last couple of seconds, to look back from a click.
        self.recent_features: deque[tuple[float, np.ndarray]] = deque(maxlen=90)
        # Training pairs: (eye features, cursor position in overlay pixels).
        self.clicks: deque[tuple[np.ndarray, tuple[float, float]]] = deque(
            maxlen=MAX_TRAINING_CLICKS
        )
        self.last_click = -math.inf
        self.mouse_was_down = False
        self.smoother = OneEuroFilter()
        self.focus = FocusMonitor()
        self.baseline_started: Optional[float] = None
        self.baseline_history: list[FocusMetrics] = []
        self.last_baseline_sample = 0.0

        self.setWindowTitle("Local Gaze Heatmap")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.preview = QLabel("Camera preview")
        self.preview.setFixedSize(320, 180)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background: #20232a; color: white;")
        self.status = QLabel("Starting local webcam tracker…")
        self.status.setWordWrap(True)
        self.reset_button = QPushButton("Reset training")
        self.reset_button.clicked.connect(self._reset_training)
        self.camera_button = QPushButton("Stop camera")
        self.camera_button.clicked.connect(self._toggle_camera)
        self.quit_button = QPushButton("Quit")
        self.quit_button.clicked.connect(QApplication.instance().quit)
        self.focus_label = QLabel("Focus: waiting for training clicks")
        self.focus_label.setWordWrap(True)
        self.baseline_button = QPushButton("Learn my focus (2 min)")
        self.baseline_button.clicked.connect(self._baseline_action)

        buttons = QHBoxLayout()
        buttons.addWidget(self.reset_button)
        buttons.addWidget(self.camera_button)
        buttons.addWidget(self.quit_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.preview)
        layout.addWidget(self.status)
        layout.addLayout(buttons)
        layout.addWidget(self.focus_label)
        layout.addWidget(self.baseline_button)
        layout.addWidget(
            QLabel(
                "Gaze movement is only a rough stability heuristic, not a reliable "
                "measure of focus. Video is processed locally."
            )
        )

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(100)
        # The overlay lets clicks through to other apps, so it never receives them;
        # poll the left button system-wide instead (a click lasts ~100 ms).
        self.mouse_timer = QTimer(self)
        self.mouse_timer.timeout.connect(self._poll_mouse)
        self.mouse_timer.start(10)
        self._start_camera()

    def _start_camera(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.worker = CameraWorker(self.camera_index)
        self.worker.frame_ready.connect(self._show_frame)
        self.worker.features_ready.connect(self._receive_features)
        self.worker.error_occurred.connect(self._camera_error)
        self.worker.start()
        self.camera_button.setText("Stop camera")
        if self.mapper.weights is None:
            self._show_training_status()
        else:
            self.status.setText("Camera is on. Tracking resumed.")

    def _toggle_camera(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
            self.worker = None
            self.camera_button.setText("Start camera")
            self.status.setText("Camera stopped. Clicks are not used for training.")
        else:
            self._start_camera()

    def _show_frame(self, image: QImage) -> None:
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        ))

    def _receive_features(self, features: object, timestamp: float) -> None:
        self.recent_features.append((timestamp, features))
        if self.mapper.weights is None:
            return
        width, height = self.overlay.width(), self.overlay.height()
        estimate = self.mapper.predict(features, width, height, clip=False)
        if estimate is None:
            return  # unlike any training frame (e.g. looking away): counts as away
        x, y = self.smoother(*estimate, timestamp)
        # The focus monitor needs off-screen estimates too (looking away).
        self.focus.add(x, y, timestamp)
        self.samples.append(
            GazeSample(float(np.clip(x, 0, width - 1)), float(np.clip(y, 0, height - 1)), timestamp)
        )

    def _poll_mouse(self) -> None:
        down = bool(ctypes.windll.user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
        if down and not self.mouse_was_down:
            self._on_click(time.monotonic(), QCursor.pos())
        self.mouse_was_down = down

    def _on_click(self, now: float, position: object) -> None:
        if self.worker is None or not self.worker.isRunning():
            return
        geometry = self.overlay.geometry()
        if not geometry.contains(position):
            return  # another monitor: the overlay only covers the primary display
        if now - self.last_click < MIN_CLICK_INTERVAL_SECONDS:
            return
        self.last_click = now
        x = float(position.x() - geometry.left())
        y = float(position.y() - geometry.top())
        frames = [
            features
            for stamp, features in self.recent_features
            if now - CLICK_EYE_WINDOW_SECONDS <= stamp <= now
        ]
        if len(frames) < 2:
            self.overlay.mark_click(x, y, used=False)
            return  # eyes not visible (blink, looking away, face out of frame)
        self.clicks.append((np.median(np.vstack(frames), axis=0), (x, y)))
        self.overlay.mark_click(x, y, used=True)
        self._retrain()

    def _retrain(self) -> None:
        if len(self.clicks) < MIN_TRAINING_CLICKS:
            self._show_training_status()
            return
        features = np.vstack([features for features, _ in self.clicks])
        targets = np.array([target for _, target in self.clicks])
        width, height = self.overlay.width(), self.overlay.height()
        spread_x = np.ptp(targets[:, 0]) / width
        spread_y = np.ptp(targets[:, 1]) / height
        if spread_x < MIN_CLICK_SPREAD[0] or spread_y < MIN_CLICK_SPREAD[1]:
            self._show_training_status(spread_x, spread_y)
            return
        first_fit = self.mapper.weights is None
        self.mapper.pixel_scale = self.overlay.pixel_scale
        try:
            self.mapper.fit(features, targets, self._click_weights())
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.status.setText(str(exc))
            return
        self.overlay.error_px = self.mapper.error_px
        if first_fit:
            self.smoother.reset()
            self.focus.configure(width, height, self.mapper.error_px)
        else:
            self.focus.set_noise(self.mapper.error_px)
        self.status.setText(
            f"Tracking. Learned from {len(self.clicks)} clicks "
            f"({self.mapper.inliers} used, the rest looked like clicks made without "
            f"looking); typical error ~{self.mapper.error_px:.0f} px. "
            "Keep using the computer normally: every click keeps refining it. "
            "After moving your seat a lot, Reset training re-learns fastest."
        )

    def _click_weights(self) -> np.ndarray:
        age = np.arange(len(self.clicks))[::-1]  # 0 for the newest click
        return 0.5 ** (age / CLICK_HALF_LIFE)

    def _show_training_status(self, spread_x: float = 1.0, spread_y: float = 1.0) -> None:
        count = len(self.clicks)
        if count < MIN_TRAINING_CLICKS:
            message = (
                f"Training: {count}/{MIN_TRAINING_CLICKS} clicks. Use your computer "
                "normally and look at what you click; each left click teaches the "
                "tracker where you are looking. Spread them around the screen."
            )
        else:
            missing = []
            if spread_x < MIN_CLICK_SPREAD[0]:
                missing.append("further left and right")
            if spread_y < MIN_CLICK_SPREAD[1]:
                missing.append("higher and lower")
            message = (
                f"Training: {count} clicks, but they are bunched together. "
                f"Click on a few things {' and '.join(missing)} on the screen."
            )
        self.status.setText(message)

    def _screen_changed(self) -> None:
        """Resolution, scaling or primary monitor changed: click positions learned on
        the old layout no longer match, so start training again."""
        had_training = len(self.clicks) > 0
        self._reset_training()
        if had_training:
            self.status.setText(
                f"Screen changed to {self.overlay.width()}x{self.overlay.height()}, so "
                "training restarted. " + self.status.text()
            )

    def _reset_training(self) -> None:
        self.clicks.clear()
        self.mapper = GazeMapper()
        self.samples.clear()
        self.smoother.reset()
        self.baseline_started = None
        self.baseline_button.setText("Learn my focus (2 min)")
        self.focus_label.setText("Focus: waiting for training clicks")
        self.focus_label.setStyleSheet("")
        self._show_training_status()

    def _camera_error(self, message: str) -> None:
        self.camera_button.setText("Start camera")
        self.status.setText(message)

    def _refresh(self) -> None:
        now = time.monotonic()
        self.samples = deque(
            (sample for sample in self.samples if now - sample.timestamp <= HISTORY_SECONDS),
            maxlen=300,
        )
        self.overlay.samples = self.samples
        self.overlay.update()

        if self.mapper.weights is not None:
            self._update_focus(now)

    def _update_focus(self, now: float) -> None:
        metrics = self.focus.metrics(now)
        if metrics is None:
            self.focus_label.setText("Focus: measuring…")
            self.focus_label.setStyleSheet("")
            return
        restless = self.focus.is_restless(metrics)
        limits = "your baseline" if self.focus.has_baseline else "default limits"
        self.focus_label.setText(
            f"Focus: {'restless' if restless else 'steady'} · "
            f"{metrics.jumps_per_min:.0f} big jumps/min (limit {self.focus.jump_limit:.0f}) · "
            f"away {metrics.away_fraction:.0%} (limit {self.focus.away_limit:.0%}) · {limits}"
        )
        self.focus_label.setStyleSheet(
            "color: #c05800; font-weight: bold;" if restless else "color: #1a7f37;"
        )

        if self.baseline_started is not None:
            if now - self.last_baseline_sample >= 1.0:
                self.last_baseline_sample = now
                self.baseline_history.append(metrics)
            remaining = BASELINE_SECONDS - (now - self.baseline_started)
            if remaining > 0:
                self.baseline_button.setText(f"Learning… {remaining:.0f}s (click to cancel)")
                return
            saved = self.focus.learn_baseline(self.baseline_history)
            self.baseline_started = None
            self.baseline_button.setText("Learn my focus again (2 min)")
            self.status.setText(
                f"Focus baseline {'saved' if saved else 'set (could not be saved to disk)'}: "
                f"reminders above {self.focus.jump_limit:.0f} big jumps/min or "
                f"{self.focus.away_limit:.0%} time away."
            )
            return

        if self.focus.should_remind(metrics, now):
            self.overlay.show_reminder()
            self.status.setText("Your gaze has been restless for a while; consider refocusing.")

    def _baseline_action(self) -> None:
        if self.baseline_started is not None:
            self.baseline_started = None
            self.baseline_button.setText("Learn my focus (2 min)")
            self.status.setText("Focus learning cancelled.")
            return
        if self.mapper.weights is None:
            self.status.setText("Train the tracker with clicks first, then learn your focus baseline.")
            return
        self.baseline_started = time.monotonic()
        self.baseline_history = []
        self.status.setText(
            "Study normally and focused for 2 minutes (read, write, think). "
            "This sets your personal reminder thresholds."
        )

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
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="webcam number to use (0, 1, ...); default: first working colour webcam",
    )
    args = parser.parse_args()

    # Draw sharply and keep cursor and overlay coordinates consistent on screens
    # with Windows display scaling (125%, 150%, ...). Must be set before QApplication.
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    overlay = HeatmapOverlay()
    panel = ControlPanel(overlay, camera_index=args.camera)
    overlay.show()
    panel.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
