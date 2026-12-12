"""Section 6 of docs/THEORY.md: focus features, personal baseline and lapse risk.

Features over the last W = 30 s (6.1):
    jumps     large saccades per minute                      (sign +1: more = worse)
    away      share of time with no gaze or gaze off screen  (+1)
    fixation  log median fixation duration                   (+1: mind-wandering
                                                              lengthens fixations)
    blinks    blinks per minute                              (+1)
    reading   share of saccades that move along a line       (-1: less = worse)

Standardised against the user's focused baseline (6.2): z_j = (f_j - mu_j) / sigma_j.
Risk (6.3):  r = sqrt( mean_j [s_j z_j]_+^2 )   over the features available now.
Prediction (6.4): least-squares line r(t) ~ a + b (t - now) over the last 20 s;
    if b > 0 is significant (b / SE(b) >= 2), the threshold theta is expected to be
    crossed in tau = (theta - a) / b seconds. A gentle cue is given if tau <= 10 s.
Reminder (6.5): r >= theta continuously for 15 s, at most every 120 s.
"""

from __future__ import annotations

import enum
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from . import config as C
from .events import Away, Blink, Event, Fixation, Saccade, SaccadeKind
from .reading import LINE_KINDS

FEATURES = ("jumps", "away", "fixation", "blinks", "reading")
SIGNS = {"jumps": 1.0, "away": 1.0, "fixation": 1.0, "blinks": 1.0, "reading": -1.0}
# Priors used until a personal baseline is learned: mean and spread of each feature.
DEFAULT_MEAN = {"jumps": 3.0, "away": 0.08, "fixation": math.log(0.5), "blinks": 15.0, "reading": 0.6}
DEFAULT_SCALE = {"jumps": 4.0, "away": 0.10, "fixation": 0.35, "blinks": 8.0, "reading": 0.25}
# A learned spread is never below these (a 2-minute baseline can be very steady).
MIN_SCALE = {"jumps": 2.0, "away": 0.05, "fixation": 0.15, "blinks": 3.0, "reading": 0.10}
BASELINE_FILE = C.SETTINGS_DIR / "focus_baseline_v2.json"


class FocusWindow:
    """Events of the last W seconds and the features computed from them (6.1)."""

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
    # Fixation radius / screen diagonal when it was learned. The features depend on
    # the radius, so it is kept fixed while this baseline is used (THEORY 6.2).
    radius_fraction: Optional[float] = None

    @classmethod
    def default(cls) -> "Baseline":
        return cls(dict(DEFAULT_MEAN), dict(DEFAULT_SCALE), False)

    @classmethod
    def learn(cls, samples: Iterable[dict[str, Optional[float]]], radius_fraction: Optional[float] = None) -> "Baseline":
        """Median and robust spread (1.4826 x MAD) of each feature while focused (6.2)."""
        samples = list(samples)
        mean, scale = dict(DEFAULT_MEAN), dict(DEFAULT_SCALE)
        for name in FEATURES:
            values = np.array([s[name] for s in samples if s.get(name) is not None], dtype=float)
            if len(values) >= 10:
                median = float(np.median(values))
                mean[name] = median
                scale[name] = max(1.4826 * float(np.median(np.abs(values - median))), MIN_SCALE[name])
        return cls(mean, scale, True, radius_fraction)

    def standardise(self, features: dict[str, Optional[float]]) -> dict[str, float]:
        """Signed z-scores s_j z_j: positive means less focused than the baseline."""
        return {
            name: SIGNS[name] * (value - self.mean[name]) / self.scale[name]
            for name, value in features.items()
            if value is not None
        }

    def save(self, path: Path = BASELINE_FILE) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {"version": 2, "mean": self.mean, "scale": self.scale, "radius_fraction": self.radius_fraction}
            path.write_text(json.dumps(data, indent=2))
            return True
        except OSError:
            return False

    @classmethod
    def load(cls, path: Path = BASELINE_FILE) -> "Baseline":
        try:
            saved = json.loads(path.read_text())
            if saved.get("version") == 2:
                mean, scale = dict(DEFAULT_MEAN), dict(DEFAULT_SCALE)
                mean.update({k: float(v) for k, v in saved["mean"].items() if k in mean})
                scale.update({k: float(v) for k, v in saved["scale"].items() if k in scale})
                radius = saved.get("radius_fraction")
                return cls(mean, scale, True, None if radius is None else float(radius))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return cls.default()


def risk_score(signed_z: dict[str, float]) -> Optional[float]:
    """r = sqrt(mean [s z]_+^2): 0 when every feature is at or better than baseline (6.3)."""
    if not signed_z:
        return None
    return math.sqrt(float(np.mean([max(0.0, z) ** 2 for z in signed_z.values()])))


@dataclass(frozen=True)
class Trend:
    level: float  # fitted r at now
    slope: float  # per second
    t_statistic: float
    seconds_to_threshold: Optional[float]


def fit_trend(times: np.ndarray, values: np.ndarray, now: float, threshold: float) -> Optional[Trend]:
    """Least-squares line through (t, r); the robust form of Newton extrapolation (6.4)."""
    if len(times) < 8:
        return None
    t = np.asarray(times) - now
    design = np.column_stack([np.ones_like(t), t])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    level, slope = float(coefficients[0]), float(coefficients[1])
    residuals = values - design @ coefficients
    dof = len(t) - 2
    sxx = float(((t - t.mean()) ** 2).sum())
    if sxx <= 0:
        return None
    se = math.sqrt(max(float(residuals @ residuals) / dof, 1e-12) / sxx)
    t_statistic = slope / se
    crossing = (threshold - level) / slope if slope > 0 and level < threshold else None
    return Trend(level, slope, t_statistic, crossing)


class Decision(str, enum.Enum):
    NONE = "none"
    CUE = "cue"  # risk rising: gentle cue
    REMIND = "remind"  # risk high for a while: reminder


@dataclass(frozen=True)
class FocusState:
    features: dict[str, Optional[float]]
    signed_z: dict[str, float]
    risk: Optional[float]
    trend: Optional[Trend]
    decision: Decision


class FocusMonitor:
    def __init__(self, baseline: Optional[Baseline] = None) -> None:
        self.baseline = baseline or Baseline.load()
        self.window = FocusWindow()
        self.history: deque[tuple[float, float]] = deque()
        self.high_since: Optional[float] = None
        self.last_reminder = -math.inf
        self.last_cue = -math.inf

    def start(self, now: float) -> None:
        self.window.reset(now)
        self.history.clear()
        self.high_since = None

    def add(self, event: Event) -> None:
        self.window.add(event)

    def assess(self, now: float, missing_for: float = 0.0, decide: bool = True) -> Optional[FocusState]:
        features = self.window.features(now, missing_for)
        if features is None:
            return None
        signed_z = self.baseline.standardise(features)
        risk = risk_score(signed_z)
        trend = None
        if risk is not None:
            self.history.append((now, risk))
        while self.history and self.history[0][0] < now - C.TREND_WINDOW_SECONDS:
            self.history.popleft()
        if len(self.history) >= 2:
            times, values = (np.array(column) for column in zip(*self.history))
            trend = fit_trend(times, values, now, C.RISK_THRESHOLD)
        decision = self._decide(now, risk, trend) if decide else Decision.NONE
        return FocusState(features, signed_z, risk, trend, decision)

    def _decide(self, now: float, risk: Optional[float], trend: Optional[Trend]) -> Decision:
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
        if (
            risk is not None
            and risk < C.RISK_THRESHOLD
            and risk >= C.RISK_THRESHOLD / 2
            and trend is not None
            and trend.seconds_to_threshold is not None
            and trend.seconds_to_threshold <= C.CUE_HORIZON_SECONDS
            and trend.t_statistic >= C.CUE_MIN_T
            and now - self.last_cue >= C.CUE_COOLDOWN_SECONDS
            and now - self.last_reminder >= C.CUE_COOLDOWN_SECONDS
        ):
            self.last_cue = now
            return Decision.CUE
        return Decision.NONE
