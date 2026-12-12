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

from . import config as C
from .representation import EyeObservation, observe


class CameraWorker(QThread):
    frame_ready = pyqtSignal(QImage)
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
                while self._running:
                    ok, frame = camera.read()
                    if not ok:
                        self.error_occurred.emit("The webcam stopped returning frames.")
                        break
                    timestamp = time.monotonic()
                    frame = cv2.flip(frame, 1)
                    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if result.multi_face_landmarks:
                        height, width = frame.shape[:2]
                        points = np.array(
                            [(p.x * width, p.y * height) for p in result.multi_face_landmarks[0].landmark]
                        )
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        self.observation_ready.emit(observe(points, gray, timestamp))
                    else:
                        self.observation_ready.emit(EyeObservation(timestamp, None, None))

                    preview = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2RGB)
                    image = QImage(
                        preview.data, preview.shape[1], preview.shape[0], preview.strides[0], QImage.Format_RGB888
                    ).copy()
                    self.frame_ready.emit(image)
        except Exception as exc:
            self.error_occurred.emit(f"Camera processing failed: {exc}")
        finally:
            camera.release()
