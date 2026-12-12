"""Section 5 of docs/THEORY.md: focus features, automatic baseline and lapse risk.

Features over the last W = 30 s (5.1):
    jumps     large saccades per minute                      (sign +1: more = worse)
    away      share of time with no gaze or gaze off screen  (+1)
    fixation  log median dwell duration                      (+1: mind-wandering
                                                              lengthens fixations)
    blinks    blinks per minute                              (+1)
    reading   share of saccades that move along a line       (-1: less = worse)

Baseline (5.2): learned automatically as the median and robust spread of each feature
over the last 10 minutes of tracking; z_j = (f_j - mu_j) / sigma_j.
Risk (5.3):  r = sqrt( mean_j [s_j z_j]_+^2 )   over the features available now.
Reminder (5.4): r >= theta continuously for 15 s, at most every 120 s.
No reminders are given until the baseline has 2 minutes of data.
"""

from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from .. import config as C
from .events import LINE_KINDS, Away, Blink, Event, Fixation, Saccade, SaccadeKind

FEATURES = ("jumps", "away", "fixation", "blinks", "reading")
SIGNS = {"jumps": 1.0, "away": 1.0, "fixation": 1.0, "blinks": 1.0, "reading": -1.0}
# Priors shown until the baseline has enough data: mean and spread of each feature.
DEFAULT_MEAN = {"jumps": 3.0, "away": 0.08, "fixation": math.log(0.5), "blinks": 15.0, "reading": 0.6}
DEFAULT_SCALE = {"jumps": 4.0, "away": 0.10, "fixation": 0.35, "blinks": 8.0, "reading": 0.25}
# A learned spread is never below these (a calm stretch can be very steady).
MIN_SCALE = {"jumps": 2.0, "away": 0.05, "fixation": 0.15, "blinks": 3.0, "reading": 0.10}


class FocusWindow:
    """Events of the last W seconds and the features computed from them (5.1)."""

    def __init__(self) -> None:
        self.reset(None)

    def reset(self, now: Optional[float]) -> None:
        self.started = now
        self.fixations: deque[Fixation] = deque()
        self.saccades: deque[Saccade] = deque()
        self.blinks: deque[Blink] = deque()
        self.away: deque[Away] = deque()

    def add(self, event: Event) -> None:
        if isinstance(event, Fixation):
            self.fixations.append(event)
        elif isinstance(event, Saccade):
            self.saccades.append(event)
        elif isinstance(event, Blink):
            self.blinks.append(event)
        elif isinstance(event, Away):
            self.away.append(event)

    def features(self, now: float, missing_for: float = 0.0) -> Optional[dict[str, Optional[float]]]:
        if self.started is None:
            return None
        cutoff = now - C.FOCUS_WINDOW_SECONDS
        for queue, end in (
            (self.fixations, lambda e: e.end),
            (self.saccades, lambda e: e.time),
            (self.blinks, lambda e: e.end),
            (self.away, lambda e: e.end),
        ):
            while queue and end(queue[0]) < cutoff:
                queue.popleft()
        span = min(C.FOCUS_WINDOW_SECONDS, now - self.started)
        if span < C.FOCUS_MIN_SPAN_SECONDS:
            return None
        start = now - span
        away = sum(max(0.0, min(a.end, now) - max(a.start, start)) for a in self.away)
        if missing_for > C.GAP_SECONDS:  # an away period still going on
            away += min(missing_for, span)
        saccades = [s for s in self.saccades if s.time >= start]
        durations = [f.duration for f in self.fixations if f.end >= start]
        return {
            "jumps": sum(s.kind == SaccadeKind.LARGE for s in saccades) * 60.0 / span,
            "away": min(1.0, away / span),
            "fixation": math.log(float(np.median(durations))) if len(durations) >= 3 else None,
            "blinks": sum(b.end >= start for b in self.blinks) * 60.0 / span,
            "reading": (sum(s.kind in LINE_KINDS for s in saccades) / len(saccades)) if len(saccades) >= 3 else None,
        }


@dataclass
class Baseline:
    mean: dict[str, float]
    scale: dict[str, float]
    learned: bool = False

    @classmethod
    def default(cls) -> "Baseline":
        return cls(dict(DEFAULT_MEAN), dict(DEFAULT_SCALE), False)

    @classmethod
    def learn(cls, samples: Iterable[dict[str, Optional[float]]]) -> "Baseline":
        """Median and robust spread (1.4826 x MAD) of each feature (5.2). The median
        ignores drifting periods as long as they are less than half of the window."""
        samples = list(samples)
        mean, scale = dict(DEFAULT_MEAN), dict(DEFAULT_SCALE)
        for name in FEATURES:
            values = np.array([s[name] for s in samples if s.get(name) is not None], dtype=float)
            if len(values) >= 10:
                median = float(np.median(values))
                mean[name] = median
                scale[name] = max(1.4826 * float(np.median(np.abs(values - median))), MIN_SCALE[name])
        return cls(mean, scale, True)

    def standardise(self, features: dict[str, Optional[float]]) -> dict[str, float]:
        """Signed z-scores s_j z_j: positive means less focused than the baseline."""
        return {
            name: SIGNS[name] * (value - self.mean[name]) / self.scale[name]
            for name, value in features.items()
            if value is not None
        }


def risk_score(signed_z: dict[str, float]) -> Optional[float]:
    """r = sqrt(mean [s z]_+^2): 0 when every feature is at or better than baseline (5.3)."""
    if not signed_z:
        return None
    return math.sqrt(float(np.mean([max(0.0, z) ** 2 for z in signed_z.values()])))


class Decision(str, enum.Enum):
    NONE = "none"
    REMIND = "remind"  # risk high for a while: reminder


@dataclass(frozen=True)
class FocusState:
    features: dict[str, Optional[float]]
    signed_z: dict[str, float]
    risk: Optional[float]
    decision: Decision


class FocusMonitor:
    def __init__(self) -> None:
        self.window = FocusWindow()
        self.last_reminder = -math.inf
        self.reset()

    def reset(self) -> None:
        """Forget everything, including the baseline (after Reset training)."""
        self.baseline = Baseline.default()
        self.samples: deque[tuple[float, dict]] = deque()  # feature samples for the baseline
        self.window.reset(None)
        self.high_since: Optional[float] = None

    def start(self, now: float) -> None:
        """Start (or restart) the 30 s feature window."""
        self.window.reset(now)
        self.high_since = None

    def add(self, event: Event) -> None:
        self.window.add(event)

    @property
    def baseline_seconds(self) -> float:
        return 0.0 if len(self.samples) < 2 else self.samples[-1][0] - self.samples[0][0]

    def _update_baseline(self, now: float, features: dict) -> None:
        self.samples.append((now, features))
        while self.samples and self.samples[0][0] < now - C.BASELINE_WINDOW_SECONDS:
            self.samples.popleft()
        if self.baseline_seconds >= C.BASELINE_MIN_SECONDS:
            self.baseline = Baseline.learn(f for _, f in self.samples)

    def assess(self, now: float, missing_for: float = 0.0) -> Optional[FocusState]:
        features = self.window.features(now, missing_for)
        if features is None:
            return None
        self._update_baseline(now, features)
        signed_z = self.baseline.standardise(features)
        risk = risk_score(signed_z)
        decision = self._decide(now, risk) if self.baseline.learned else Decision.NONE
        return FocusState(features, signed_z, risk, decision)

    def _decide(self, now: float, risk: Optional[float]) -> Decision:
        if risk is None or risk < C.RISK_THRESHOLD:
            self.high_since = None
        elif self.high_since is None:
            self.high_since = now
        if (
            self.high_since is not None
            and now - self.high_since >= C.RISK_SUSTAIN_SECONDS
            and now - self.last_reminder >= C.REMINDER_COOLDOWN_SECONDS
        ):
            self.last_reminder = now
            self.start(now)  # measure afresh, so refocusing counts straight away
            return Decision.REMIND
        return Decision.NONE
