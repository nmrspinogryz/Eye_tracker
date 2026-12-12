"""Webcam thread: frames -> FaceMesh landmarks -> EyeObservation (section 1)."""

from __future__ import annotations

import time
from typing import Optional

# cv2 and mediapipe must be imported before PyQt5 on Windows, or mediapipe's
# DLLs fail to load.
import cv2
import mediapipe as mp
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from .. import config as C
from ..core.representation import LEFT_EYE, RIGHT_EYE, CornerSmoother, EyeObservation, observe, patch_image, patch_outline

PREVIEW_W, PREVIEW_H = 400, 225
# FaceMesh iris landmarks (with refine_landmarks): centre, then four rim points.
IRISES = ((468, 469, 470, 471, 472), (473, 474, 475, 476, 477))
GREEN, ORANGE, RED = (120, 200, 140), (60, 160, 240), (80, 80, 230)  # BGR


def _qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    if rgb.ndim == 2:
        return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_Grayscale8).copy()
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()


def annotate(frame: np.ndarray, points: np.ndarray | None, observation: EyeObservation) -> np.ndarray:
    """Preview with the eye detection drawn on: the sampled region of each eye,
    corners and lids, and the iris. Green: eyes used; orange: closed; red: no face."""
    scale = PREVIEW_W / frame.shape[1]
    preview = cv2.resize(frame, (PREVIEW_W, int(round(frame.shape[0] * scale))))
    if points is None:
        _label(preview, "no face found", RED)
        return preview
    colour = GREEN if observation.features is not None else ORANGE
    p = points * scale
    for (c1, c2), (upper, lower) in (LEFT_EYE, RIGHT_EYE):
        box = patch_outline(points[c1], points[c2]) * scale
        cv2.polylines(preview, [box.astype(np.int32)], True, colour, 1, cv2.LINE_AA)
        for index in (c1, c2, upper, lower):
            cv2.circle(preview, tuple(np.round(p[index]).astype(int)), 1, colour, -1, cv2.LINE_AA)
    if observation.features is not None:
        for centre, *rim in IRISES:
            radius = float(np.mean([np.linalg.norm(p[r] - p[centre]) for r in rim]))
            cv2.circle(preview, tuple(np.round(p[centre]).astype(int)), max(1, int(round(radius))), (230, 220, 120), 1, cv2.LINE_AA)
    label = "eyes tracked" if observation.features is not None else "eyes closed / too small"
    if observation.openness is not None:
        label += f"  openness {observation.openness:.2f}"
    _label(preview, label, colour)
    return preview


def _label(image: np.ndarray, text: str, colour: tuple) -> None:
    """Text on a dark strip, readable on any background."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(image, (4, 4), (12 + w, 12 + h), (35, 32, 32), -1)
    cv2.putText(image, text, (8, 8 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


class CameraWorker(QThread):
    frame_ready = pyqtSignal(QImage)  # annotated preview
    eyes_ready = pyqtSignal(QImage)  # the two eye patches the model sees
    observation_ready = pyqtSignal(object)  # EyeObservation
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
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAMERA_HEIGHT)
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
                break
        return fallback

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
                corners = CornerSmoother()  # restarts by itself after a gap of 0.3 s
                while self._running:
                    ok, frame = camera.read()
                    if not ok:
                        self.error_occurred.emit("The webcam stopped returning frames.")
                        break
                    timestamp = time.monotonic()
                    frame = cv2.flip(frame, 1)
                    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    points = None
                    if result.multi_face_landmarks:
                        height, width = frame.shape[:2]
                        points = corners(
                            np.array([(p.x * width, p.y * height) for p in result.multi_face_landmarks[0].landmark]),
                            timestamp,
                        )
                        observation = observe(points, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), timestamp)
                    else:
                        observation = EyeObservation(timestamp, None, None)
                    self.observation_ready.emit(observation)
                    preview = annotate(frame, points, observation)
                    self.frame_ready.emit(_qimage(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)))
                    if observation.features is not None:
                        self.eyes_ready.emit(_qimage(patch_image(observation.features)))
        except Exception as exc:
            self.error_occurred.emit(f"Camera processing failed: {exc}")
        finally:
            camera.release()
