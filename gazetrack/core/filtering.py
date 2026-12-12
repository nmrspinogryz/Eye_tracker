"""Section 3 of docs/THEORY.md: One Euro filter (Casiez, Roussel & Vogel 2012).

    a(f)  = 1 / (1 + 1 / (2 pi f dt))                       smoothing factor of cutoff f
    v_t   = a(f_d) (s_t - y_{t-1}) / dt + (1 - a(f_d)) v_{t-1}
    f_c   = f_min + beta |v_t|                              cutoff rises with speed
    y_t   = a(f_c) s_t + (1 - a(f_c)) y_{t-1}
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .. import config as C


def smoothing_factor(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(
        self,
        min_cutoff: float = C.ONE_EURO_MIN_CUTOFF_HZ,
        beta: float = C.ONE_EURO_BETA,
        d_cutoff: float = C.ONE_EURO_DERIVATIVE_CUTOFF_HZ,
        max_gap: float = C.ONE_EURO_MAX_GAP_SECONDS,
    ) -> None:
        self.min_cutoff, self.beta, self.d_cutoff, self.max_gap = min_cutoff, beta, d_cutoff, max_gap
        self.reset()

    def reset(self) -> None:
        self.previous: Optional[np.ndarray] = None
        self.velocity: Optional[np.ndarray] = None
        self.previous_time = 0.0

    def __call__(self, point: np.ndarray, timestamp: float) -> np.ndarray:
        point = np.asarray(point, dtype=np.float64)
        dt = timestamp - self.previous_time
        if self.previous is None or point.shape != self.previous.shape or dt <= 0 or dt > self.max_gap:
            self.previous, self.velocity, self.previous_time = point, np.zeros_like(point), timestamp
            return point
        a_d = smoothing_factor(self.d_cutoff, dt)
        self.velocity = a_d * (point - self.previous) / dt + (1 - a_d) * self.velocity
        a = smoothing_factor(self.min_cutoff + self.beta * float(np.linalg.norm(self.velocity)), dt)
        self.previous = a * point + (1 - a) * self.previous
        self.previous_time = timestamp
        return self.previous
