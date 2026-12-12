"""Section 1 of docs/THEORY.md: from a camera frame to an eye-image vector x.

Pipeline per eye e:
    T_e      similarity transform from the two eye corners (rotate level, scale to
             a fixed eye width, centre)                          -> aligned patch P
    mu, sig  weighted mean and spread of P under the weight map m
    x_e      = sqrt(m) * (P - mu) / sig                            (length W*H)
and x = [x_left, x_right] in R^D, D = 2*W*H.

Consequence used throughout (Proposition 1.1): every x has the same norm,
|x|^2 = 2 * sum(m), so Euclidean distance, cosine similarity and dot product
order pairs identically: |a - b|^2 = 2E (1 - cos(a, b)) with E = 2 * sum(m).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from . import config as C

# FaceMesh landmark indices: (corner, corner) and (upper lid, lower lid) per eye.
LEFT_EYE = ((33, 133), (159, 145))
RIGHT_EYE = ((362, 263), (386, 374))


def weight_map(width: int = C.PATCH_W, height: int = C.PATCH_H) -> np.ndarray:
    """m(u, v): Gaussian centred on the eye opening (not on the iris; see 1.2)."""
    u = np.arange(width) - (width - 1) / 2.0
    v = np.arange(height) - (height - 1) / 2.0
    su, sv = C.WEIGHT_SIGMA_U * width, C.WEIGHT_SIGMA_V * height
    return np.exp(-0.5 * ((u[None, :] / su) ** 2 + (v[:, None] / sv) ** 2))


WEIGHTS = weight_map()
WEIGHTS_SQRT = np.sqrt(WEIGHTS)
FEATURE_DIM = 2 * C.PATCH_W * C.PATCH_H
# |x|^2 for every feature vector (Proposition 1.1).
FEATURE_SQUARED_NORM = 2.0 * float(WEIGHTS.sum())


def normalise_patch(patch: np.ndarray) -> np.ndarray:
    """x_e = sqrt(m) (P - mu) / sigma, with mu and sigma weighted by m (eq. 1.3)."""
    patch = patch.astype(np.float64)
    total = WEIGHTS.sum()
    mean = (WEIGHTS * patch).sum() / total
    spread = math.sqrt((WEIGHTS * (patch - mean) ** 2).sum() / total) + 1e-6
    return (WEIGHTS_SQRT * (patch - mean) / spread).astype(np.float32).ravel()


def alignment_matrix(corner_a: np.ndarray, corner_b: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """2x3 affine T_e mapping frame pixels to patch pixels (eq. 1.1)."""
    if corner_b[0] < corner_a[0]:
        corner_a, corner_b = corner_b, corner_a  # keep the patch upright
    centre = (corner_a + corner_b) / 2.0
    dx, dy = corner_b - corner_a
    eye_width = math.hypot(dx, dy)
    cos, sin = dx / eye_width, dy / eye_width
    k = out_w / (C.PATCH_SPAN * eye_width)  # patch pixels per frame pixel
    rotation = k * np.array([[cos, sin], [-sin, cos]])  # k R(-theta)
    shift = np.array([out_w / 2.0, out_h / 2.0]) - rotation @ centre
    return np.hstack([rotation, shift[:, None]])


def crop_eye(gray: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray) -> np.ndarray:
    """Aligned PATCH_W x PATCH_H grey patch: rendered at 2x, then area-averaged."""
    out_w, out_h = 2 * C.PATCH_W, 2 * C.PATCH_H
    matrix = alignment_matrix(corner_a, corner_b, out_w, out_h)
    big = cv2.warpAffine(
        gray, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.resize(big, (C.PATCH_W, C.PATCH_H), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class EyeObservation:
    """One camera frame. features is None when the eyes are closed or unusable;
    openness is None when no face was found."""

    timestamp: float
    features: Optional[np.ndarray]
    openness: Optional[float]


def observe(points: Sequence[np.ndarray], gray: np.ndarray, timestamp: float) -> EyeObservation:
    """Eye vector and openness from FaceMesh landmarks given in frame pixels.

    points[i] is landmark i as (x, y) pixels. Openness o = lid gap / eye width,
    averaged over both eyes (eq. 1.7).
    """
    patches, openness = [], []
    usable = True
    for corners, lids in (LEFT_EYE, RIGHT_EYE):
        corner_a, corner_b = points[corners[0]], points[corners[1]]
        eye_width = float(np.linalg.norm(corner_b - corner_a))
        if eye_width < C.MIN_EYE_WIDTH_PX:
            return EyeObservation(timestamp, None, None)
        ratio = float(np.linalg.norm(points[lids[1]] - points[lids[0]])) / eye_width
        openness.append(ratio)
        if ratio < C.MIN_EYE_OPENNESS:
            usable = False
        elif usable:
            patches.append(normalise_patch(crop_eye(gray, corner_a, corner_b)))
    features = np.concatenate(patches) if usable else None
    return EyeObservation(timestamp, features, float(np.mean(openness)))
