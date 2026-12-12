"""Section 2 of docs/THEORY.md: kernel ridge regression from eye vectors to the screen.

Model (eq. 2.2):  s_hat(x) = b + sum_i alpha_i K(x, x_i),  K(a, b) = exp(-|a-b|^2 / 2h^2)
Training (2.3):   b = sum w_i s_i / sum w_i,  alpha = (K + lambda D)^-1 (S - b),
                  D = diag(w_max / w_i)
Selection (2.5):  (h, lambda) minimising the median exact leave-one-out error,
                  LOO residual_i = -alpha_i / (A^-1)_ii
Robustness (2.6): clicks whose held-out error is far above the median are dropped.
Novelty (2.7):    no estimate when x is far from every training vector.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import config as C


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix of |a_i - b_j|^2."""
    d2 = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d2, 0.0)


class GazeMapper:
    def __init__(self, pixel_scale: float = 1.0) -> None:
        self.pixel_scale = pixel_scale  # screen diagonal / 1080p diagonal
        self.alpha: Optional[np.ndarray] = None  # (n, 2)
        self.offset = np.zeros(2)
        self.bandwidth = 1.0
        self.ridge = 0.01
        self.train_features = np.zeros((0, 0))
        self.keep = np.zeros(0, dtype=bool)  # which of the given clicks were used
        self.loo_residuals = np.zeros((0, 2))
        self.novelty_d2 = math.inf
        self.error_px = C.ERROR_FLOOR_PX

    @property
    def trained(self) -> bool:
        return self.alpha is not None

    @property
    def inliers(self) -> int:
        return int(self.keep.sum())

    # -- linear algebra (2.4) -------------------------------------------------------
    @staticmethod
    def _factor(d2: np.ndarray, weight: np.ndarray, bandwidth: float) -> tuple:
        """With r = sqrt(w / w_max), R = diag(r): K + lambda D = R^-1 (RKR + lambda I) R^-1.
        Eigendecompose RKR = Q diag(eig) Q^T once; then every lambda costs O(n^2)."""
        kernel = np.exp(-d2 / (2.0 * bandwidth**2))
        r = np.sqrt(weight / weight.max())
        eigenvalues, q = np.linalg.eigh(r[:, None] * kernel * r[None, :])
        return r, q, np.maximum(eigenvalues, 0.0)

    @staticmethod
    def _solve(factor: tuple, targets: np.ndarray, weight: np.ndarray, ridge: float) -> tuple:
        """alpha, offset b, and exact LOO residuals (prediction minus target)."""
        r, q, eigenvalues = factor
        offset = weight @ targets / weight.sum()
        shrink = 1.0 / (eigenvalues + ridge)
        alpha = r[:, None] * (q @ (shrink[:, None] * (q.T @ (r[:, None] * (targets - offset)))))
        inverse_diagonal = r**2 * ((q**2) @ shrink)  # (A^-1)_ii
        return alpha, offset, -alpha / inverse_diagonal[:, None]

    # -- training (2.3, 2.5, 2.6) ---------------------------------------------------
    def fit(self, features: np.ndarray, targets: np.ndarray, weight: np.ndarray) -> None:
        """features (n, D), targets (n, 2) screen pixels, weight (n,) recency weights."""
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        weight = np.asarray(weight, dtype=np.float64)
        n = len(features)
        d2_all = squared_distances(features, features)
        median_distance = math.sqrt(max(float(np.median(d2_all[~np.eye(n, dtype=bool)])), 1e-12))

        def select(keep: np.ndarray) -> tuple[float, float]:
            d2 = d2_all[np.ix_(keep, keep)]
            scores = {}
            for factor_h in C.BANDWIDTH_FACTORS:
                bandwidth = factor_h * median_distance
                factor = self._factor(d2, weight[keep], bandwidth)
                for ridge in C.RIDGES:
                    loo = self._solve(factor, targets[keep], weight[keep], ridge)[2]
                    scores[(bandwidth, ridge)] = float(np.median(np.linalg.norm(loo, axis=1)))
            return min(scores, key=scores.get)

        def held_out_errors(keep: np.ndarray, bandwidth: float, ridge: float) -> np.ndarray:
            factor = self._factor(d2_all[np.ix_(keep, keep)], weight[keep], bandwidth)
            alpha, offset, loo = self._solve(factor, targets[keep], weight[keep], ridge)
            errors = np.empty(n)
            errors[keep] = np.linalg.norm(loo, axis=1)
            if (~keep).any():  # dropped clicks were not in the fit: plain prediction
                kernel = np.exp(-d2_all[np.ix_(~keep, keep)] / (2.0 * bandwidth**2))
                errors[~keep] = np.linalg.norm(kernel @ alpha + offset - targets[~keep], axis=1)
            return errors

        keep = np.ones(n, dtype=bool)
        bandwidth, ridge = select(keep)
        floor = C.OUTLIER_FLOOR_PX * self.pixel_scale
        for _ in range(C.OUTLIER_ROUNDS):
            errors = held_out_errors(keep, bandwidth, ridge)
            new_keep = errors <= max(C.OUTLIER_FACTOR * float(np.median(errors[keep])), floor)
            if new_keep.sum() < 6 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        bandwidth, ridge = select(keep)
        d2 = d2_all[np.ix_(keep, keep)]
        alpha, offset, loo = self._solve(self._factor(d2, weight[keep], bandwidth), targets[keep], weight[keep], ridge)
        if not np.all(np.isfinite(alpha)):
            raise ValueError("Training was unstable. Keep clicking; check the lighting.")

        nearest = d2 + np.diag(np.full(int(keep.sum()), np.inf))
        self.novelty_d2 = C.NOVELTY_FACTOR * float(np.median(nearest.min(axis=1)))
        self.train_features = features[keep]
        self.alpha, self.offset = alpha, offset
        self.bandwidth, self.ridge = bandwidth, ridge
        self.keep, self.loo_residuals = keep, loo
        self.error_px = max(
            C.ERROR_FLOOR_PX * self.pixel_scale,
            C.ERROR_LOO_FACTOR * float(np.median(np.linalg.norm(loo, axis=1))),
        )

    # -- prediction (2.2, 2.7) -----------------------------------------------------
    def predict(self, features: np.ndarray) -> Optional[np.ndarray]:
        """Unclipped screen position, or None if x resembles no training vector."""
        if self.alpha is None:
            raise RuntimeError("Train the tracker before estimating gaze.")
        d2 = squared_distances(np.asarray(features, dtype=np.float64)[None, :], self.train_features)[0]
        if d2.min() > self.novelty_d2:
            return None
        return np.exp(-d2 / (2.0 * self.bandwidth**2)) @ self.alpha + self.offset

    def predict_many(self, features: np.ndarray) -> np.ndarray:
        """Rows of predictions for many vectors; NaN rows where novel (for analysis)."""
        d2 = squared_distances(np.asarray(features, dtype=np.float64), self.train_features)
        out = np.exp(-d2 / (2.0 * self.bandwidth**2)) @ self.alpha + self.offset
        out[d2.min(axis=1) > self.novelty_d2] = np.nan
        return out


def recency_weights(count: int, half_life: float = C.CLICK_HALF_LIFE) -> np.ndarray:
    """w_i = 0.5 ** (age_i / half-life), age 0 for the newest of `count` clicks (eq. 2.1)."""
    age = np.arange(count)[::-1]
    return 0.5 ** (age / half_life)
