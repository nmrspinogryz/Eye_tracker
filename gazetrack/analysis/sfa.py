"""8.2: Slow Feature Analysis on unlabelled eye vectors (Wiskott & Sejnowski 2002).

Find projections y = W^T (x - mean) that change slowly in time:
    minimise  Delta(y_j) = E[(y_j,t+1 - y_j,t)^2]
    subject to E[y_j] = 0, Var(y_j) = 1, y_j uncorrelated with y_i (i < j).
Solution: whiten with PCA (z = Lambda^-1/2 U^T (x - mean), first p components), then
take the eigenvectors of Cov(z_t+1 - z_t) with the smallest eigenvalues; those
eigenvalues are the slowness Delta of each feature.

Test of THEORY.md 1.6: if gaze is the slowest structured cause of image change, the
first slow features should predict the click-trained gaze estimate s_hat linearly
(cross-validated R^2), better than the same number of PCA components.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SlowFeatures:
    mean: np.ndarray
    pca: np.ndarray  # (D, p) whitening projection
    rotation: np.ndarray  # (p, k) slow directions in whitened space
    slowness: np.ndarray  # (k,)
    pca_variance: np.ndarray  # (p,)

    def transform(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) @ self.pca @ self.rotation

    def principal(self, features: np.ndarray) -> np.ndarray:
        """Whitened PCA components (the comparison baseline)."""
        return (features - self.mean) @ self.pca


def segment_ids(times: np.ndarray, max_gap: float = 0.1) -> np.ndarray:
    """Consecutive frames closer than max_gap share a segment; differences never cross one."""
    return np.concatenate([[0], np.cumsum(np.diff(times) > max_gap)])


def fit_slow_features(features: np.ndarray, segments: np.ndarray, components: int = 40, slow: int = 10) -> SlowFeatures:
    x = features.astype(np.float64)
    mean = x.mean(axis=0)
    centred = x - mean
    covariance = centred.T @ centred / len(x)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:components]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    keep = eigenvalues > 1e-9 * eigenvalues[0]
    eigenvalues, vectors = eigenvalues[keep], vectors[:, keep]
    pca = vectors / np.sqrt(eigenvalues)
    z = centred @ pca
    same = segments[1:] == segments[:-1]
    dz = (z[1:] - z[:-1])[same]
    slowness, rotation = np.linalg.eigh(dz.T @ dz / max(len(dz), 1))
    slow = min(slow, len(slowness))
    return SlowFeatures(mean, pca, rotation[:, :slow], slowness[:slow], eigenvalues)


def cross_validated_r2(inputs: np.ndarray, targets: np.ndarray, folds: int = 5) -> np.ndarray:
    """Linear regression with intercept, contiguous folds (respects time). R^2 per target column."""
    n = len(inputs)
    predictions = np.empty_like(targets, dtype=np.float64)
    bounds = np.linspace(0, n, folds + 1).astype(int)
    design = np.column_stack([np.ones(n), inputs])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        train = np.ones(n, dtype=bool)
        train[lo:hi] = False
        coefficients, *_ = np.linalg.lstsq(design[train], targets[train], rcond=None)
        predictions[lo:hi] = design[lo:hi] @ coefficients
    sse = ((predictions - targets) ** 2).sum(axis=0)
    sst = ((targets - targets.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - sse / sst


def compare_with_gaze(model: SlowFeatures, features: np.ndarray, gaze: np.ndarray, max_k: int = 10) -> dict[str, np.ndarray]:
    """R^2 of s_hat (x and y) from the first k slow features versus the first k PCs."""
    slow = model.transform(features)
    principal = model.principal(features)
    ks = np.arange(1, min(max_k, slow.shape[1]) + 1)
    return {
        "k": ks,
        "sfa": np.array([cross_validated_r2(slow[:, :k], gaze) for k in ks]),
        "pca": np.array([cross_validated_r2(principal[:, :k], gaze) for k in ks]),
    }
