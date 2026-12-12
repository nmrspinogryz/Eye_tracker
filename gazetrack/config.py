"""Tunable constants, grouped by the section of docs/THEORY.md that defines them.

Units are given in each name or comment. Pixel quantities marked "@1080p" were
tuned on a 1920x1080 screen and are multiplied by the screen's pixel scale
(its diagonal divided by the 1080p diagonal) at run time.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

REFERENCE_DIAGONAL = math.hypot(1920, 1080)
SETTINGS_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "GazeTracker"
SESSIONS_DIR = SETTINGS_DIR / "sessions"

# --- Camera -----------------------------------------------------------------
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720

# --- 1. Representation --------------------------------------------------------
PATCH_W, PATCH_H = 32, 16  # patch size per eye; feature dimension D = 2 * W * H
PATCH_SPAN = 1.6  # patch width in eye widths (corner to corner)
WEIGHT_SIGMA_U = 0.22  # weight map width, fraction of PATCH_W
WEIGHT_SIGMA_V = 0.30  # weight map height, fraction of PATCH_H
MIN_EYE_OPENNESS = 0.14  # lid gap / eye width below this: eye closed
MIN_EYE_WIDTH_PX = 8.0  # eye narrower than this in the camera frame: too far away

# --- 2. Mapping (click training, kernel ridge regression) ---------------------
CLICK_EYE_WINDOW_SECONDS = 0.35  # eye frames before a click that describe it
MIN_CLICK_INTERVAL_SECONDS = 0.25  # double-clicks count once
MIN_CLICK_FRAMES = 2
MIN_TRAINING_CLICKS = 12
MAX_TRAINING_CLICKS = 200
CLICK_HALF_LIFE = 40.0  # clicks; weight 0.5 ** (age / half-life)
MIN_CLICK_SPREAD = (0.4, 0.3)  # share of screen width / height clicks must span
BANDWIDTH_FACTORS = (0.5, 0.75, 1.0, 1.5)  # times the median inter-click distance
RIDGES = (0.003, 0.01, 0.03, 0.1)
OUTLIER_FACTOR = 4.0  # drop clicks with LOO error > this x median ...
OUTLIER_FLOOR_PX = 150.0  # ... and above this @1080p
OUTLIER_ROUNDS = 3
NOVELTY_FACTOR = 10.0  # no estimate if nearest training distance^2 > this x typical
ERROR_FLOOR_PX = 35.0  # reported error never below this @1080p
ERROR_LOO_FACTOR = 1.5  # reported error = this x median LOO error

# --- 3. Filtering (One Euro) ----------------------------------------------------
ONE_EURO_MIN_CUTOFF_HZ = 0.6
ONE_EURO_BETA = 0.004  # s/px
ONE_EURO_DERIVATIVE_CUTOFF_HZ = 1.0
ONE_EURO_MAX_GAP_SECONDS = 0.5  # restart the filter after a longer gap

# --- 4. Events (fixations, saccades, blinks, away) -------------------------------
FIXATION_NOISE_FACTOR = 2.5  # fixation radius = max(this x error, ...)
FIXATION_MIN_RADIUS_FRACTION = 0.035  # ... this x screen diagonal)
FIXATION_MIN_DURATION_SECONDS = 0.10
FIXATION_CENTROID_MIN_GAIN = 0.1  # centroid forgets old samples at least this fast
GAP_SECONDS = 0.6  # eyes missing longer than this: away, not a blink
BLINK_MIN_SECONDS, BLINK_MAX_SECONDS = 0.05, 0.6
OFF_SCREEN_MARGIN = 0.1  # gaze further off screen than this share: looking away
LARGE_JUMP_FRACTION = 0.25  # of the screen diagonal
RETURN_SWEEP_MIN_DX = 0.15  # leftward, share of screen width
RETURN_SWEEP_MAX_DY = 0.08  # share of screen height

# --- 5. Reading model (next fixation) ---------------------------------------------
READING_MEMORY = 40  # fixations the reading statistics remember (forgetting horizon)
READING_PRIOR_COUNT = 1.0  # Dirichlet pseudo-count per transition type
READING_MIN_TRANSITIONS = 6  # before predictions are made

# --- 6. Focus (features, baseline, lapse risk) ------------------------------------
FOCUS_WINDOW_SECONDS = 30.0
FOCUS_MIN_SPAN_SECONDS = 10.0
FOCUS_SAMPLE_SECONDS = 1.0
BASELINE_SECONDS = 120.0
RISK_THRESHOLD = 1.4  # r above this: drifting (see THEORY.md 6.3)
RISK_SUSTAIN_SECONDS = 15.0  # reminder after r stays above threshold this long
REMINDER_COOLDOWN_SECONDS = 120.0
TREND_WINDOW_SECONDS = 20.0  # least-squares trend of r over this window
CUE_HORIZON_SECONDS = 10.0  # gentle cue if r is predicted to cross within this
CUE_MIN_T = 2.0  # slope must be this many standard errors above zero
CUE_COOLDOWN_SECONDS = 60.0

# --- Overlay appearance ------------------------------------------------------------
HISTORY_SECONDS = 5.0
HEATMAP_MAX_OPACITY = 0.25
HEATMAP_COLORS = ((0.0, (110, 170, 190)), (0.55, (125, 185, 160)), (1.0, (215, 200, 150)))
ARROW_RGBA = (205, 225, 215, 80)
HEATMAP_CELL_PX = 8
