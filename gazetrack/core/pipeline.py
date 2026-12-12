"""The full processing chain without any UI.

    observation x_t --(2) mapping--> s_t --(3) One Euro--> y_t --(4) events--> e_k
         e_k --(5) focus window--> features f_t --> risk r_t --> reminder
Clicks (2.1) and quick calibration (2.1b) add training pairs (consensus x, screen point).
A click is one training event; a whole calibration is one event, so its pairs share an age.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .. import config as C
from .events import Event, EventDetector
from .filtering import OneEuroFilter
from .focus import FocusMonitor, FocusState
from .mapping import GazeMapper, recency_weights
from .representation import EyeObservation, consensus


@dataclass
class FrameResult:
    raw: Optional[np.ndarray] = None  # s_t, unclipped
    smooth: Optional[np.ndarray] = None  # y_t, unclipped
    events: list[Event] = field(default_factory=list)


@dataclass
class ClickResult:
    used: bool  # eye frames were available
    trained: bool = False  # the model was (re)fitted
    spread: tuple[float, float] = (1.0, 1.0)
    error: Optional[str] = None


class GazePipeline:
    def __init__(self, width: int, height: int, pixel_scale: float = 1.0) -> None:
        self.focus = FocusMonitor()
        self.smoother = OneEuroFilter()
        self.recent_features: deque[tuple[float, np.ndarray]] = deque(maxlen=90)
        # Training pairs (x_i, s_i, event number). One click or one calibration is one event.
        self.clicks: list[tuple[np.ndarray, tuple[float, float], int]] = []
        self.events_seen = 0
        self.last_click = -math.inf
        self.set_screen(width, height, pixel_scale)

    # -- setup ------------------------------------------------------------------------
    def set_screen(self, width: int, height: int, pixel_scale: float) -> None:
        """New screen geometry: old click targets no longer apply, so training restarts."""
        self.width, self.height, self.pixel_scale = width, height, pixel_scale
        self.detector = EventDetector(width, height)
        self.reset_training()

    def reset_training(self) -> None:
        self.clicks.clear()
        self.events_seen = 0
        self.mapper = GazeMapper(self.pixel_scale)
        self.smoother.reset()
        self.detector.configure(self.width, self.height, self.mapper.error_px)
        self.focus.reset()
        self.radius_frozen = False

    @property
    def trained(self) -> bool:
        return self.mapper.trained

    # -- per frame (sections 2-4) ------------------------------------------------------------
    def observe(self, observation: EyeObservation) -> FrameResult:
        t, features = observation.timestamp, observation.features
        result = FrameResult()
        if features is not None:
            self.recent_features.append((t, features))
        if self.mapper.trained:
            if features is not None:
                result.raw = self.mapper.predict(features)
                if result.raw is not None:
                    result.smooth = self.smoother(result.raw, t).copy()
            result.events = self.detector.update(t, result.smooth, observation.openness)
            for event in result.events:
                self.focus.add(event)
        return result

    # -- clicks (section 2) ---------------------------------------------------------------
    def click(self, now: float, x: float, y: float) -> Optional[ClickResult]:
        """A left click at (x, y) screen pixels. None if ignored (double-click)."""
        if now - self.last_click < C.MIN_CLICK_INTERVAL_SECONDS:
            return None
        self.last_click = now
        frames = [f for stamp, f in self.recent_features if now - C.CLICK_EYE_WINDOW_SECONDS <= stamp <= now]
        if len(frames) < C.MIN_CLICK_FRAMES:
            return ClickResult(used=False)
        self._add([(consensus(frames), (x, y))])
        return self.retrain(now)

    def add_pairs(self, pairs: list, now: float) -> ClickResult:
        """Training pairs from quick calibration (2.1b): one training event."""
        self._add(pairs)
        return self.retrain(now)

    def _add(self, pairs: list) -> None:
        for features, target in pairs:
            self.clicks.append((features, (float(target[0]), float(target[1])), self.events_seen))
        self.events_seen += 1
        while len(self.clicks) > C.MAX_TRAINING_CLICKS:
            del self.clicks[self._most_redundant_oldest()]

    def _most_redundant_oldest(self) -> int:
        """Index to drop when over capacity (2.1): among the pairs of the oldest event,
        the one in the most crowded part of the screen,
            c_i = sum_{j != i} exp(-|s_i - s_j|^2 / 2 sigma^2),  sigma = 0.08 L,
        so screen coverage is kept. Each removal lowers its neighbours' c, so repeated
        removals spread out instead of following the order the pairs arrived in."""
        oldest = min(event for _, _, event in self.clicks)
        candidates = [i for i, (_, _, event) in enumerate(self.clicks) if event == oldest]
        if len(candidates) == 1:
            return candidates[0]
        targets = np.array([s for _, s, _ in self.clicks])
        sigma = C.TRIM_CROWDING_FRACTION * math.hypot(self.width, self.height)
        d2 = ((targets[candidates][:, None, :] - targets[None, :, :]) ** 2).sum(axis=2)
        crowding = np.exp(-d2 / (2.0 * sigma**2)).sum(axis=1) - 1.0  # minus the point itself
        return candidates[int(np.argmax(crowding))]

    def retrain(self, now: float) -> ClickResult:
        if len(self.clicks) < C.MIN_TRAINING_CLICKS:
            return ClickResult(used=True)
        features = np.vstack([f for f, _, _ in self.clicks])
        targets = np.array([s for _, s, _ in self.clicks])
        ages = (self.events_seen - 1) - np.array([event for _, _, event in self.clicks])
        spread = (float(np.ptp(targets[:, 0]) / self.width), float(np.ptp(targets[:, 1]) / self.height))
        if spread[0] < C.MIN_CLICK_SPREAD[0] or spread[1] < C.MIN_CLICK_SPREAD[1]:
            return ClickResult(used=True, spread=spread)
        first_fit = not self.mapper.trained
        try:
            self.mapper.fit(features, targets, recency_weights(ages))
        except (ValueError, np.linalg.LinAlgError) as exc:
            return ClickResult(used=True, spread=spread, error=str(exc))
        if first_fit:
            self.smoother.reset()
            self.detector.configure(self.width, self.height, self.mapper.error_px)
            self.focus.start(now)
        if not self.radius_frozen:
            self.detector.set_noise(self.mapper.error_px)
        return ClickResult(used=True, trained=True, spread=spread)

    # -- once per second (section 5) --------------------------------------------------------
    def tick(self, now: float) -> Optional[FocusState]:
        state = self.focus.assess(now, self.detector.missing_for(now))
        if self.focus.baseline.learned and not self.radius_frozen:
            # The features depend on the fixation radius, so it is fixed once the
            # baseline exists; otherwise a changing error estimate would shift the
            # features with no change in behaviour (THEORY 5.2).
            self.radius_frozen = True
        return state
