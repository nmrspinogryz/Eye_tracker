"""The full processing chain without any UI (used by the app, the simulator and tests).

    observation x_t --(2) mapping--> s_t --(3) One Euro--> y_t --(4) events--> e_k
         e_k --(5) reading model--> next-fixation prediction
         e_k --(6) focus window--> features f_t --> risk r_t --> cue / reminder
Clicks (2.1) add training pairs (median x over the last 0.35 s, cursor position).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import config as C
from .events import Event, EventDetector, Saccade
from .filtering import OneEuroFilter
from .focus import Baseline, FocusMonitor, FocusState
from .mapping import GazeMapper, recency_weights
from .reading import LINE_KINDS, ReadingModel
from .recording import SessionRecorder
from .representation import EyeObservation


@dataclass
class FrameResult:
    raw: Optional[np.ndarray] = None  # s_t, unclipped
    smooth: Optional[np.ndarray] = None  # y_t, unclipped
    events: list[Event] = field(default_factory=list)


@dataclass
class ClickResult:
    used: bool  # eye frames were available
    trained: bool = False  # the model was (re)fitted
    first_fit: bool = False
    spread: tuple[float, float] = (1.0, 1.0)
    error: Optional[str] = None


class GazePipeline:
    def __init__(self, width: int, height: int, pixel_scale: float = 1.0, baseline: Optional[Baseline] = None) -> None:
        self.focus = FocusMonitor(baseline)
        self.recorder: Optional[SessionRecorder] = None
        self.smoother = OneEuroFilter()
        self.reading = ReadingModel()
        self.recent_features: deque[tuple[float, np.ndarray]] = deque(maxlen=90)
        self.clicks: deque[tuple[np.ndarray, tuple[float, float]]] = deque(maxlen=C.MAX_TRAINING_CLICKS)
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
        self.mapper = GazeMapper(self.pixel_scale)
        self.smoother.reset()
        self.detector.configure(self.width, self.height, self.mapper.error_px)
        self.reading.reset()
        self.focus.window.reset(None)
        self.anchor: Optional[np.ndarray] = None  # where reading last happened
        self.baseline_started: Optional[float] = None
        self.baseline_samples: list[dict] = []

    @property
    def trained(self) -> bool:
        return self.mapper.trained

    # -- per frame (sections 2-5) ------------------------------------------------------------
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
                self._handle_event(event)
        if self.recorder is not None:
            self.recorder.frame(t, observation.openness, features, result.raw, result.smooth)
        return result

    def _handle_event(self, event: Event) -> None:
        self.focus.add(event)
        self.reading.observe(event)
        if isinstance(event, Saccade) and event.kind in LINE_KINDS:
            self.anchor = np.array(event.target)
        if self.recorder is not None:
            stamp = getattr(event, "start", getattr(event, "time", 0.0))
            self.recorder.event(type(event).__name__.lower(), stamp, event=event)

    def predicted_next_fixation(self) -> Optional[np.ndarray]:
        pending = self.reading.pending
        return None if pending is None or pending.mode == "stay" else pending.target

    # -- clicks (section 2) ---------------------------------------------------------------
    def click(self, now: float, x: float, y: float) -> Optional[ClickResult]:
        """A left click at (x, y) screen pixels. None if ignored (double-click)."""
        if now - self.last_click < C.MIN_CLICK_INTERVAL_SECONDS:
            return None
        self.last_click = now
        frames = [f for stamp, f in self.recent_features if now - C.CLICK_EYE_WINDOW_SECONDS <= stamp <= now]
        features = np.median(np.vstack(frames), axis=0) if len(frames) >= C.MIN_CLICK_FRAMES else None
        if self.recorder is not None:
            self.recorder.click(now, x, y, features)
        if features is None:
            return ClickResult(used=False)
        self.clicks.append((features, (x, y)))
        return self.retrain(now)

    def retrain(self, now: float) -> ClickResult:
        if len(self.clicks) < C.MIN_TRAINING_CLICKS:
            return ClickResult(used=True)
        features = np.vstack([f for f, _ in self.clicks])
        targets = np.array([s for _, s in self.clicks])
        spread = (float(np.ptp(targets[:, 0]) / self.width), float(np.ptp(targets[:, 1]) / self.height))
        if spread[0] < C.MIN_CLICK_SPREAD[0] or spread[1] < C.MIN_CLICK_SPREAD[1]:
            return ClickResult(used=True, spread=spread)
        first_fit = not self.mapper.trained
        try:
            self.mapper.fit(features, targets, recency_weights(len(self.clicks)))
        except (ValueError, np.linalg.LinAlgError) as exc:
            return ClickResult(used=True, spread=spread, error=str(exc))
        if first_fit:
            self.smoother.reset()
            self.detector.configure(self.width, self.height, self.mapper.error_px)
            self.reading.reset()
            self.focus.start(now)
        self._set_radius()
        if self.recorder is not None:
            self.recorder.event(
                "model", now, error_px=self.mapper.error_px, bandwidth=self.mapper.bandwidth,
                ridge=self.mapper.ridge, clicks=len(self.clicks), inliers=self.mapper.inliers,
                radius=self.detector.radius,
            )
        return ClickResult(used=True, trained=True, first_fit=first_fit, spread=spread)

    # -- once per second (section 6) --------------------------------------------------------
    def tick(self, now: float) -> Optional[FocusState]:
        # No cues or reminders while the focused baseline is being learned.
        state = self.focus.assess(now, self.detector.missing_for(now), decide=self.baseline_started is None)
        if state is None:
            return None
        if self.recorder is not None:
            self.recorder.event("focus", now, state=state)
            if state.decision.value != "none":
                self.recorder.event(state.decision.value, now)
        if self.baseline_started is not None:
            self.baseline_samples.append(state.features)
        return state

    def _set_radius(self) -> None:
        """rho from the mapping error, or the baseline's frozen rho (THEORY 6.2)."""
        fraction = self.focus.baseline.radius_fraction
        if fraction is not None:
            self.detector.set_radius(fraction * self.detector.diagonal)
        else:
            self.detector.set_noise(self.mapper.error_px)

    def cue_point(self) -> Optional[np.ndarray]:
        return self.anchor if self.anchor is not None else self.detector.current_centre

    # -- baseline and self-reports ------------------------------------------------------------
    def start_baseline(self, now: float) -> None:
        self.baseline_started, self.baseline_samples = now, []

    def cancel_baseline(self) -> None:
        self.baseline_started = None

    def baseline_remaining(self, now: float) -> Optional[float]:
        if self.baseline_started is None:
            return None
        return C.BASELINE_SECONDS - (now - self.baseline_started)

    def finish_baseline(self, now: float, save: bool = True) -> bool:
        """Learn the baseline (and save it). Returns whether it was saved to disk."""
        fraction = self.detector.radius / self.detector.diagonal
        self.focus.baseline = Baseline.learn(self.baseline_samples, fraction)
        self.baseline_started = None
        self._set_radius()
        if self.recorder is not None:
            self.recorder.event("baseline", now, baseline=self.focus.baseline)
        return self.focus.baseline.save() if save else False

    def self_report(self, now: float) -> None:
        if self.recorder is not None:
            self.recorder.event("self_report", now)
