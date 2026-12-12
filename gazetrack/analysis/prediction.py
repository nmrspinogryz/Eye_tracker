"""8.3: Frame-level extrapolation (Newton) and fixation-level prediction (reading model).

Newton backward-difference extrapolation of order k (THEORY.md 5.4):
    s_hat_{t+1} = sum_{j=0..k} nabla^j s_t = sum_{i=0..k} (-1)^i C(k+1, i+1) s_{t-i}
With white noise of standard deviation sigma per coordinate (THEORY.md 5.4):
    predictor vs. true position:      Var = (C(2k+2, k+1) - 1) sigma^2 per coordinate
    predictor vs. next noisy sample:  Var =  C(2k+2, k+1)      sigma^2 per coordinate
The second is what can be measured, so 2-D RMS = sqrt(2) sigma sqrt(C(2k+2, k+1)).
"""

from __future__ import annotations

from math import comb

import numpy as np

from ..events import Away, EventDetector, Fixation, Saccade
from ..reading import ReadingModel


def newton_coefficients(order: int) -> np.ndarray:
    """Weights on s_t, s_{t-1}, ..., s_{t-k}."""
    return np.array([(-1) ** i * comb(order + 1, i + 1) for i in range(order + 1)], dtype=float)


def noise_gain(order: int, against_measurement: bool = True) -> float:
    """sqrt of the variance factor; see the module docstring."""
    return float(np.sqrt(comb(2 * order + 2, order + 1) - (0 if against_measurement else 1)))


def runs(times: np.ndarray, points: np.ndarray, max_dt: float = 0.06, min_length: int = 6) -> list[np.ndarray]:
    """Split a sampled 2-D series into runs without gaps or missing values."""
    valid = np.all(np.isfinite(points), axis=1)
    out, start = [], None
    for i in range(len(points)):
        joined = valid[i] and start is not None and times[i] - times[i - 1] <= max_dt
        if valid[i] and not joined:
            if start is not None and i - start >= min_length:
                out.append(points[start:i])
            start = i
        elif not valid[i]:
            if start is not None and i - start >= min_length:
                out.append(points[start:i])
            start = None
    if start is not None and len(points) - start >= min_length:
        out.append(points[start:])
    return out


def split_at_jumps(series: list[np.ndarray], threshold: float, min_length: int = 6) -> list[np.ndarray]:
    """Cut runs wherever one frame-to-frame step exceeds threshold (a saccade), leaving
    the within-fixation pieces where only noise and slow drift remain."""
    pieces = []
    for run in series:
        cuts = np.flatnonzero(np.linalg.norm(np.diff(run, axis=0), axis=1) > threshold) + 1
        pieces += [p for p in np.split(run, cuts) if len(p) >= min_length]
    return pieces


def newton_errors(series: list[np.ndarray], max_order: int = 3) -> np.ndarray:
    """RMS 2-D one-step error of order-k extrapolation, k = 0..max_order."""
    errors = []
    for order in range(max_order + 1):
        weights = newton_coefficients(order)
        squared = []
        for run in series:
            for t in range(order, len(run) - 1):
                predicted = weights @ run[t - np.arange(order + 1)]
                squared.append(((predicted - run[t + 1]) ** 2).sum())
        errors.append(np.sqrt(np.mean(squared)) if squared else np.nan)
    return np.array(errors)


def least_squares_errors(series: list[np.ndarray], window: int = 6) -> float:
    """RMS error of extrapolating a straight line fitted to the last `window` samples."""
    t = np.arange(window, dtype=float)
    design = np.column_stack([np.ones(window), t])
    projector = np.array([1.0, window]) @ np.linalg.pinv(design)  # value at t = window
    squared = [
        ((projector @ run[i - window : i] - run[i]) ** 2).sum()
        for run in series
        for i in range(window, len(run))
    ]
    return float(np.sqrt(np.mean(squared))) if squared else float("nan")


def noise_sigma(series: list[np.ndarray]) -> float:
    """Per-coordinate white-noise sigma from second differences.

    Each coordinate of nabla^2 s is N(0, 6 sigma^2), so |nabla^2 s|^2 / (6 sigma^2) is
    chi-squared with 2 degrees of freedom, whose median is 2 ln 2. The median ignores
    the few second differences that contain saccades."""
    values = np.concatenate([((r[2:] - 2 * r[1:-1] + r[:-2]) ** 2).sum(axis=1) for r in series if len(r) >= 3])
    return float(np.sqrt(np.median(values) / (6.0 * 2.0 * np.log(2.0))))


def replay_events(
    times: np.ndarray,
    gaze: np.ndarray,
    openness: np.ndarray,
    width: float,
    height: float,
    errors: list[tuple[float, float]],
) -> tuple[list, ReadingModel]:
    """Run the event detector and reading model over a recording (smoothed gaze).
    errors: (time, error_px) from model fits, applied as they happened."""
    detector = EventDetector(width, height, errors[0][1] if errors else 40.0)
    reading = ReadingModel()
    events, next_error = [], 1
    for t, point, o in zip(times, gaze, openness):
        while next_error < len(errors) and errors[next_error][0] <= t:
            detector.set_noise(errors[next_error][1])
            next_error += 1
        if errors and t < errors[0][0]:
            continue  # before the first model fit there is no gaze estimate
        p = point if np.all(np.isfinite(point)) else None
        for event in detector.update(float(t), p, None if not np.isfinite(o) else float(o)):
            reading.observe(event)
            events.append(event)
    for event in detector.flush():
        reading.observe(event)
        events.append(event)
    return events, reading


def summarise_events(events: list) -> dict[str, object]:
    fixations = [e for e in events if isinstance(e, Fixation)]
    saccades = [e for e in events if isinstance(e, Saccade)]
    kinds: dict[str, int] = {}
    for s in saccades:
        kinds[s.kind.value] = kinds.get(s.kind.value, 0) + 1
    return {
        "fixations": len(fixations),
        "durations": np.array([f.duration for f in fixations]),
        "saccade_kinds": kinds,
        "away_periods": sum(isinstance(e, Away) for e in events),
    }
