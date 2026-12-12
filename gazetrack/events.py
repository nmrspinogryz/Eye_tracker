"""Section 4 of docs/THEORY.md: segmenting the gaze signal into events.

Input per camera frame: the smoothed gaze estimate y_t (or None) and eye openness o_t
(or None when no face is visible). Output: a stream of events

    Fixation  maximal run of samples within radius rho of a running centroid (4.1)
    Saccade   the displacement between consecutive fixations, classified (4.2)
    Blink     eyes closed for 50-600 ms while the face stays visible (4.3)
    Away      no usable gaze, or gaze off screen, for longer than 600 ms (4.3)

The radius rho = max(2.5 * error, 0.035 * screen diagonal) is set from the mapping's
own error estimate: displacements smaller than the tracker's noise are not saccades.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from . import config as C


class SaccadeKind(str, enum.Enum):
    FORWARD = "forward"  # rightward, along a line
    REGRESSION = "regression"  # short leftward, along a line
    RETURN = "return"  # long leftward sweep to the next line
    LARGE = "large"  # more than a quarter of the screen diagonal, not a return
    OTHER = "other"  # vertical or diagonal moves


@dataclass(frozen=True)
class Fixation:
    start: float
    end: float
    x: float
    y: float
    samples: int

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass(frozen=True)
class Saccade:
    time: float  # start of the landing fixation
    origin: tuple[float, float]
    target: tuple[float, float]
    kind: SaccadeKind

    @property
    def vector(self) -> np.ndarray:
        return np.subtract(self.target, self.origin)


@dataclass(frozen=True)
class Blink:
    start: float
    end: float


@dataclass(frozen=True)
class Away:
    start: float
    end: float


Event = Union[Fixation, Saccade, Blink, Away]


def classify_saccade(vector: np.ndarray, width: float, height: float) -> SaccadeKind:
    """Equation 4.2: thresholds as shares of the screen."""
    dx, dy = float(vector[0]), float(vector[1])
    along_line = abs(dy) < C.RETURN_SWEEP_MAX_DY * height
    if along_line and dx < -C.RETURN_SWEEP_MIN_DX * width:
        return SaccadeKind.RETURN
    if math.hypot(dx, dy) > C.LARGE_JUMP_FRACTION * math.hypot(width, height):
        return SaccadeKind.LARGE
    if along_line:
        return SaccadeKind.FORWARD if dx > 0 else SaccadeKind.REGRESSION
    return SaccadeKind.OTHER


class EventDetector:
    def __init__(self, width: float = 1920, height: float = 1080, error_px: float = 40.0) -> None:
        self.configure(width, height, error_px)

    def configure(self, width: float, height: float, error_px: float) -> None:
        self.width, self.height = float(width), float(height)
        self.set_noise(error_px)
        self.reset()

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    def set_noise(self, error_px: float) -> None:
        """rho = max(2.5 * error, 0.035 * diagonal), unless a radius was fixed."""
        self.radius = max(C.FIXATION_NOISE_FACTOR * error_px, C.FIXATION_MIN_RADIUS_FRACTION * self.diagonal)

    def set_radius(self, radius_px: float) -> None:
        self.radius = float(radius_px)

    def reset(self) -> None:
        # Current fixation candidate.
        self.centre: Optional[np.ndarray] = None
        self.count = 0
        self.start = 0.0
        self.last = 0.0
        self.pending: Optional[tuple[np.ndarray, float]] = None
        self.previous_fixation: Optional[Fixation] = None
        # Missing gaze (blink or away) and closed eyes.
        self.missing_since: Optional[float] = None
        self.closed_since: Optional[float] = None
        self.last_time: Optional[float] = None

    @property
    def current_centre(self) -> Optional[np.ndarray]:
        return None if self.centre is None else self.centre.copy()

    def on_screen(self, point: np.ndarray) -> bool:
        m = C.OFF_SCREEN_MARGIN
        return (-m * self.width <= point[0] <= (1 + m) * self.width) and (
            -m * self.height <= point[1] <= (1 + m) * self.height
        )

    def missing_for(self, now: float) -> float:
        """Seconds the gaze has been missing up to now (0 if present)."""
        return 0.0 if self.missing_since is None else max(0.0, now - self.missing_since)

    def update(self, timestamp: float, gaze: Optional[np.ndarray], openness: Optional[float]) -> list[Event]:
        events: list[Event] = []
        self.last_time = timestamp
        self._update_blink(timestamp, openness, events)
        if gaze is None or not self.on_screen(gaze):
            if self.missing_since is None:
                self.missing_since = timestamp
            return events
        if self.missing_since is not None:
            gap_start, self.missing_since = self.missing_since, None
            if timestamp - gap_start > C.GAP_SECONDS:
                self._close_fixation(events)
                self.previous_fixation = None  # no saccade across an away period
                events.append(Away(gap_start, timestamp))
        self._add_point(np.asarray(gaze, dtype=np.float64), timestamp, events)
        return events

    def flush(self) -> list[Event]:
        """Close the open fixation (end of a recording)."""
        events: list[Event] = []
        self._close_fixation(events)
        return events

    # -- 4.3 blinks -------------------------------------------------------------------
    def _update_blink(self, timestamp: float, openness: Optional[float], events: list[Event]) -> None:
        closed = openness is not None and openness < C.MIN_EYE_OPENNESS
        if closed and self.closed_since is None:
            self.closed_since = timestamp
        elif not closed and self.closed_since is not None:
            duration = timestamp - self.closed_since
            if openness is not None and C.BLINK_MIN_SECONDS <= duration <= C.BLINK_MAX_SECONDS:
                events.append(Blink(self.closed_since, timestamp))
            self.closed_since = None

    # -- 4.1 fixations ----------------------------------------------------------------
    def _add_point(self, point: np.ndarray, timestamp: float, events: list[Event]) -> None:
        if self.centre is None:
            self._start_fixation(point, timestamp, 1)
            return
        if np.linalg.norm(point - self.centre) <= self.radius:
            self.pending = None
            self.count += 1
            gain = max(1.0 / self.count, C.FIXATION_CENTROID_MIN_GAIN)
            self.centre = (1 - gain) * self.centre + gain * point
            self.last = timestamp
            return
        # Outside: a saccade needs a second, agreeing sample, so one noisy frame
        # cannot end a fixation.
        if self.pending is None or np.linalg.norm(point - self.pending[0]) > self.radius:
            self.pending = (point, timestamp)
            return
        first, first_time = self.pending
        self._close_fixation(events)
        self._start_fixation((first + point) / 2.0, first_time, 2)
        self.last = timestamp

    def _start_fixation(self, centre: np.ndarray, timestamp: float, count: int) -> None:
        self.centre, self.count, self.start, self.last = centre, count, timestamp, timestamp
        self.pending = None

    def _close_fixation(self, events: list[Event]) -> None:
        if self.centre is None:
            return
        fixation = Fixation(self.start, self.last, float(self.centre[0]), float(self.centre[1]), self.count)
        self.centre, self.pending = None, None
        if fixation.duration < C.FIXATION_MIN_DURATION_SECONDS:
            return  # too short to be a fixation; the saccade spans it
        previous = self.previous_fixation
        if previous is not None:
            vector = fixation.centre - previous.centre
            kind = classify_saccade(vector, self.width, self.height)
            events.append(Saccade(fixation.start, (previous.x, previous.y), (fixation.x, fixation.y), kind))
        events.append(fixation)
        self.previous_fixation = fixation
