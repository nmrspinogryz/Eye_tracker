"""8.1: Is the eye-vector space metrically meaningful?

Hypothesis (THEORY.md 1.4): for two clicks whose screen targets are delta pixels apart,
    E[d^2] = c0 + A (1 - exp(-delta^2 / (4 l^2)))
c0 is the frame-noise floor (d^2 between two looks at the same spot), A the
saturation level and l the gaze scale over which distance still grows. A monotone,
non-saturating relation over the screen would mean Euclidean distance is globally
meaningful; saturation at small l means it is meaningful only locally.
"""

from __future__ import annotations

import numpy as np


def click_pairs(features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Screen separation delta_ij and eye-vector distance d2_ij for all pairs i < j."""
    i, j = np.triu_indices(len(features), k=1)
    delta = np.linalg.norm(targets[i] - targets[j], axis=1)
    f = features.astype(np.float64)
    sq = (f * f).sum(axis=1)
    d2 = np.maximum(sq[i] + sq[j] - 2.0 * np.einsum("ij,ij->i", f[i], f[j]), 0.0)
    return delta, d2


def fit_saturation(delta: np.ndarray, d2: np.ndarray) -> dict[str, float]:
    """Least squares over (c0, A) for each l on a log grid; best l by squared error."""
    best = None
    for ell in np.geomspace(5.0, 5000.0, 160):
        phi = 1.0 - np.exp(-(delta**2) / (4.0 * ell**2))
        design = np.column_stack([np.ones_like(phi), phi])
        (c0, amplitude), *_ = np.linalg.lstsq(design, d2, rcond=None)
        if amplitude <= 0:
            continue
        sse = float(((design @ [c0, amplitude] - d2) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(c0), float(amplitude), float(ell))
    if best is None:
        return {"c0": float(np.mean(d2)), "A": 0.0, "ell": float("nan"), "r2": 0.0}
    sse, c0, amplitude, ell = best
    sst = float(((d2 - d2.mean()) ** 2).sum())
    return {"c0": c0, "A": amplitude, "ell": ell, "r2": 1.0 - sse / sst if sst > 0 else 0.0}


def saturation_curve(fit: dict[str, float], delta: np.ndarray) -> np.ndarray:
    return fit["c0"] + fit["A"] * (1.0 - np.exp(-(delta**2) / (4.0 * fit["ell"] ** 2)))


def binned_medians(delta: np.ndarray, d2: np.ndarray, bins: int = 12) -> np.ndarray:
    """Rows of (median delta, median d2, 25th, 75th percentile of d2) per quantile bin."""
    edges = np.quantile(delta, np.linspace(0, 1, bins + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (delta >= lo) & (delta <= hi)
        if sel.sum() >= 3:
            rows.append((np.median(delta[sel]), *np.percentile(d2[sel], [50, 25, 75])))
    return np.array(rows)


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation (no ties correction; fine for continuous data)."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def temporal_continuity(times: np.ndarray, features: np.ndarray, max_dt: float = 0.06, seed: int = 0) -> dict[str, float]:
    """Median d^2 between consecutive frames versus random pairs of frames (THEORY 1.5)."""
    f = features.astype(np.float64)
    consecutive = np.diff(times) <= max_dt
    step = ((f[1:] - f[:-1]) ** 2).sum(axis=1)[consecutive]
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(f), (2, min(20000, len(f) * 4)))
    random = ((f[a] - f[b]) ** 2).sum(axis=1)
    return {
        "consecutive_median": float(np.median(step)) if len(step) else float("nan"),
        "random_median": float(np.median(random)),
        "ratio": float(np.median(step) / np.median(random)) if len(step) else float("nan"),
    }
