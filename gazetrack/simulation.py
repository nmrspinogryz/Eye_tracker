"""Synthetic eyes and scanpaths for tests and demonstrations (not real data).

render_features(gaze)  draws two cartoon eyes whose iris position follows the gaze
                       direction, adds sensor noise, and normalises them like
                       representation.normalise_patch does with camera patches.
scanpath(...)          a reader: fixations stepping along lines, regressions, return
                       sweeps, blinks; during "lapse" intervals, long fixations,
                       random large jumps, more blinks and looking away.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from . import config as C
from .representation import normalise_patch


@dataclass
class Frame:
    t: float
    gaze: Optional[np.ndarray]  # true gaze on screen (px), None when away or blinking
    openness: Optional[float]  # None when the face is not visible
    lapse: bool


class EyeRenderer:
    def __init__(self, width: int, height: int, seed: int = 0, noise: float = 6.0) -> None:
        self.width, self.height = width, height
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.light = 1.0
        self.head_offset = np.zeros(2)  # seat shift, in gaze-angle units

    def _eye(self, gx: float, gy: float, shift: float) -> np.ndarray:
        s = 4
        wb, hb = C.PATCH_W * s, C.PATCH_H * s
        image = np.full((hb, wb), 140, np.uint8)
        cx, cy = wb / 2 + shift * s, hb / 2
        axes = (int(0.31 * C.PATCH_W * s), int(0.20 * C.PATCH_H * (1 - 0.3 * gy) * s))
        cv2.ellipse(image, (int(cx), int(cy)), axes, 0, 0, 360, 225, -1)
        mask = np.zeros_like(image)
        cv2.ellipse(mask, (int(cx), int(cy)), axes, 0, 0, 360, 255, -1)
        iris = np.zeros_like(image)
        cv2.circle(iris, (int(cx + gx * 5.5 * s), int(cy + gy * 2.0 * s)), int(4.3 * s), 255, -1)
        image[(iris > 0) & (mask > 0)] = 55
        small = cv2.resize(image, (C.PATCH_W, C.PATCH_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        small = small * self.light + self.rng.normal(0, self.noise, small.shape)
        return np.clip(small, 0, 255)

    def features(self, gaze: np.ndarray) -> np.ndarray:
        g = (np.asarray(gaze) / [self.width, self.height] - 0.5) * 1.6 + self.head_offset
        return np.concatenate([normalise_patch(self._eye(g[0], g[1], 0.0)), normalise_patch(self._eye(g[0], g[1], 0.6))])


def scanpath(
    duration: float,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    lapses: Sequence[tuple[float, float]] = (),
    seed: int = 0,
    step_px: float = 140.0,
) -> list[Frame]:
    """A reading scanpath sampled at fps; during lapse intervals the reader drifts."""
    rng = np.random.default_rng(seed)
    left, right = 0.15 * width, 0.80 * width
    top, line_height = 0.15 * height, 0.06 * height
    x, line = left, 0
    frames: list[Frame] = []
    t = 0.0
    dt = 1.0 / fps

    def in_lapse(time: float) -> bool:
        return any(a <= time < b for a, b in lapses)

    while t < duration:
        lapse = in_lapse(t)
        # Choose the next fixation.
        if lapse:
            fixation_time = rng.gamma(4.0, 0.15)  # longer, ~0.6 s
            if rng.random() < 0.15:  # look away from the screen
                away = rng.uniform(1.0, 3.0)
                frames += [Frame(t + i * dt, None, None, True) for i in range(int(away * fps))]
                t += int(away * fps) * dt
                continue
            target = rng.uniform([0.05 * width, 0.05 * height], [0.95 * width, 0.95 * height])
        else:
            fixation_time = rng.gamma(5.0, 0.05)  # ~0.25 s
            u = rng.random()
            if u < 0.10 and x > left + step_px:
                x -= step_px * rng.uniform(0.5, 1.2)  # regression
            elif x + step_px > right:
                x, line = left + rng.normal(0, 10), (line + 1) % 12  # return sweep
            else:
                x += step_px * rng.uniform(0.8, 1.2)
            target = np.array([x, top + line * line_height])
        blink_rate = 0.5 if lapse else 0.2  # per fixation
        for i in range(max(1, int(fixation_time * fps))):
            frames.append(Frame(t, target + rng.normal(0, 3, 2), 0.32, lapse))
            t += dt
        if rng.random() < blink_rate:
            for i in range(int(rng.uniform(0.1, 0.25) * fps)):
                frames.append(Frame(t, None, 0.05, lapse))
                t += dt
    return frames


@dataclass
class SimulationLog:
    lapses: Sequence[tuple[float, float]]  # absolute times
    reading_start: float
    decisions: list[tuple[float, str]]
    states: list[tuple[float, object]]
    pipeline: object
    folder: Optional[object]
    tracking: list[tuple[float, float]]  # (time, |s_hat - true gaze|) per tracked frame


def simulate_session(
    duration: float = 600.0,
    lapses: Sequence[tuple[float, float]] = ((240.0, 300.0), (420.0, 470.0)),
    width: int = 1920,
    height: int = 1080,
    seed: int = 0,
    root: Optional[object] = None,
    training_clicks: int = 60,
    no_look_rate: float = 0.15,
    learn_baseline: bool = True,
) -> SimulationLog:
    """Run the whole pipeline on a synthetic user: click training, then reading with lapses.

    Lapse times are relative to the start of reading. If root is given, the session is
    recorded there (for the analysis tool). Self-reports are made 2 s before each lapse ends.
    """
    from .focus import Baseline
    from .pipeline import GazePipeline
    from .recording import SessionRecorder
    from .representation import FEATURE_DIM, EyeObservation

    rng = np.random.default_rng(seed + 1)
    renderer = EyeRenderer(width, height, seed)
    pipeline = GazePipeline(width, height, float(np.hypot(width, height) / C.REFERENCE_DIAGONAL), Baseline.default())
    if root is not None:
        pipeline.recorder = SessionRecorder(width, height, FEATURE_DIM, root)
    t = 1000.0
    dt = 1.0 / 30.0

    # Click training: look at a target for 0.4 s, then click it (sometimes without looking).
    for _ in range(training_clicks):
        target = rng.uniform([0.03 * width, 0.03 * height], [0.97 * width, 0.97 * height])
        for _ in range(12):
            pipeline.observe(EyeObservation(t, renderer.features(target + rng.normal(0, 3, 2)), 0.32))
            t += dt
        clicked = target if rng.random() >= no_look_rate else rng.uniform([0, 0], [width, height])
        pipeline.click(t, float(clicked[0]), float(clicked[1]))
        t += dt

    start = t
    absolute_lapses = [(start + a, start + b) for a, b in lapses]
    reports = [b - 2.0 for _, b in absolute_lapses]
    if learn_baseline:
        pipeline.start_baseline(start + C.FOCUS_MIN_SPAN_SECONDS)
    decisions, states, tracking = [], [], []
    next_tick, next_click = start + 1.0, start + 5.0
    for frame in scanpath(duration, width, height, lapses=lapses, seed=seed):
        now = start + frame.t
        features = None if frame.gaze is None else renderer.features(frame.gaze)
        result = pipeline.observe(EyeObservation(now, features, frame.openness))
        if result.raw is not None and frame.gaze is not None:
            tracking.append((now, float(np.linalg.norm(result.raw - frame.gaze))))
        if frame.gaze is not None and not frame.lapse and now >= next_click:
            pipeline.click(now, float(frame.gaze[0]), float(frame.gaze[1]))
            next_click = now + rng.uniform(4.0, 10.0)
        while reports and now >= reports[0]:
            pipeline.self_report(reports.pop(0))
        if now >= next_tick:
            next_tick += C.FOCUS_SAMPLE_SECONDS
            state = pipeline.tick(now)
            remaining = pipeline.baseline_remaining(now)
            if remaining is not None and remaining <= 0:
                pipeline.finish_baseline(now, save=False)
            if state is not None:
                states.append((now, state))
                if state.decision.value != "none" and remaining is None:
                    decisions.append((now, state.decision.value))
    folder = None
    if pipeline.recorder is not None:
        folder = pipeline.recorder.folder
        pipeline.recorder.close()
        pipeline.recorder = None
    return SimulationLog(absolute_lapses, start, decisions, states, pipeline, folder, tracking)
