"""Section 5 of docs/THEORY.md: predicting the next fixation while reading.

The fixation sequence c_1, c_2, ... is modelled as a Markov chain over transition
types m in {forward, regression, return, large, other} with probabilities pi_m
estimated from the last READING_MEMORY transitions (Dirichlet-smoothed counts, 5.1).

Point prediction of c_{k+1} given c_k (5.2):
    not reading (pi_forward + pi_return < 1/2):  c_hat = c_k           (persistence)
    reading, before the right margin x_R:        c_hat = c_k + mu_fwd  (median forward step)
    reading, past the right margin:              c_hat = (x_L, y_k + dy_line)
x_L, x_R and dy_line are medians of where return sweeps land, start, and how far
down they go. Skill is measured against persistence (5.3):
    skill = 1 - sum |c_hat - c_{k+1}|^2 / sum |c_k - c_{k+1}|^2
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import config as C
from .events import Away, Event, Fixation, Saccade, SaccadeKind

LINE_KINDS = (SaccadeKind.FORWARD, SaccadeKind.REGRESSION, SaccadeKind.RETURN)


@dataclass(frozen=True)
class Prediction:
    made_at: float
    origin: np.ndarray
    target: np.ndarray
    mode: str  # "forward", "return" or "stay"


@dataclass(frozen=True)
class PredictionOutcome:
    prediction: Prediction
    actual: np.ndarray

    @property
    def error(self) -> float:
        return float(np.linalg.norm(self.prediction.target - self.actual))

    @property
    def persistence_error(self) -> float:
        return float(np.linalg.norm(self.prediction.origin - self.actual))


class ReadingModel:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.transitions: deque[Saccade] = deque(maxlen=C.READING_MEMORY)
        self.fixations: deque[Fixation] = deque(maxlen=C.READING_MEMORY)
        self.outcomes: deque[PredictionOutcome] = deque(maxlen=100)
        self.pending: Optional[Prediction] = None
        self.last_saccade: Optional[Saccade] = None

    # -- 5.1 statistics -----------------------------------------------------------------
    def probabilities(self) -> dict[SaccadeKind, float]:
        counts = {kind: C.READING_PRIOR_COUNT for kind in SaccadeKind}
        for saccade in self.transitions:
            counts[saccade.kind] += 1
        total = sum(counts.values())
        return {kind: count / total for kind, count in counts.items()}

    def line_following(self) -> Optional[float]:
        """Share of recent transitions that move along a line (a reading index)."""
        if len(self.transitions) < 3:
            return None
        return sum(s.kind in LINE_KINDS for s in self.transitions) / len(self.transitions)

    def _vectors(self, kind: SaccadeKind) -> np.ndarray:
        return np.array([s.vector for s in self.transitions if s.kind == kind]).reshape(-1, 2)

    def parameters(self) -> Optional[dict[str, object]]:
        """mu_fwd, x_L, x_R, dy_line; None until enough forward steps were seen."""
        forward = self._vectors(SaccadeKind.FORWARD)
        if len(forward) < 2 or len(self.fixations) < 3:
            return None
        returns = [s for s in self.transitions if s.kind == SaccadeKind.RETURN]
        xs = np.array([f.x for f in self.fixations])
        if returns:
            left = float(np.median([s.target[0] for s in returns]))
            right = float(np.median([s.origin[0] for s in returns]))
            line_step = float(np.median([s.vector[1] for s in returns]))
        else:
            left, right, line_step = float(np.percentile(xs, 10)), float(np.percentile(xs, 90)), 0.0
        return {
            "forward_step": np.median(forward, axis=0),
            "left": left,
            "right": right,
            "line_step": line_step,
        }

    # -- 5.2 prediction -----------------------------------------------------------------
    def predict(self, fixation: Fixation) -> Prediction:
        origin = fixation.centre
        stay = Prediction(fixation.end, origin, origin, "stay")
        if len(self.transitions) < C.READING_MIN_TRANSITIONS:
            return stay
        pi = self.probabilities()
        if pi[SaccadeKind.FORWARD] + pi[SaccadeKind.RETURN] < 0.5:
            return stay
        parameters = self.parameters()
        if parameters is None:
            return stay
        step = parameters["forward_step"]
        if origin[0] + step[0] > parameters["right"]:
            target = np.array([parameters["left"], origin[1] + parameters["line_step"]])
            return Prediction(fixation.end, origin, target, "return")
        return Prediction(fixation.end, origin, origin + step, "forward")

    # -- updates ------------------------------------------------------------------------
    def observe(self, event: Event) -> Optional[PredictionOutcome]:
        """Feed detector events. Returns the scored outcome when a predicted fixation lands."""
        if isinstance(event, Away):
            self.pending = None
            return None
        if isinstance(event, Saccade):
            self.transitions.append(event)
            return None
        if not isinstance(event, Fixation):
            return None
        outcome = None
        if self.pending is not None:
            outcome = PredictionOutcome(self.pending, event.centre)
            self.outcomes.append(outcome)
        self.fixations.append(event)
        self.pending = self.predict(event)
        return outcome

    # -- 5.3 evaluation -----------------------------------------------------------------
    def skill(self) -> Optional[float]:
        scored = [o for o in self.outcomes if o.prediction.mode != "stay"]
        if len(scored) < 5:
            return None
        model = sum(o.error**2 for o in scored)
        persistence = sum(o.persistence_error**2 for o in scored)
        return 1.0 - model / persistence if persistence > 0 else None
