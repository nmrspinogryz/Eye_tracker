"""8.4: Does the lapse risk r_t anticipate self-reported drifts?

Event-triggered average: mean r at each lag tau in [-60, +10] s around self-reports.
A rise before tau = 0 means the features move before the person notices.
Discrimination: AUC of r_t for "a self-report follows within H seconds"
(Mann-Whitney statistic; 0.5 = chance).
"""

from __future__ import annotations

import numpy as np


def event_triggered_average(
    times: np.ndarray, values: np.ndarray, events: np.ndarray, before: float = 60.0, after: float = 10.0, step: float = 1.0
) -> dict[str, np.ndarray]:
    lags = np.arange(-before, after + step / 2, step)
    rows = []
    for event in events:
        if event - before < times[0] or event + after > times[-1]:
            continue
        rows.append(np.interp(event + lags, times, values))
    if not rows:
        return {"lags": lags, "mean": np.full_like(lags, np.nan), "sem": np.full_like(lags, np.nan), "n": 0}
    data = np.array(rows)
    sem = data.std(axis=0, ddof=1) / np.sqrt(len(data)) if len(data) > 1 else np.zeros(len(lags))
    return {"lags": lags, "mean": data.mean(axis=0), "sem": sem, "n": len(data)}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([positive, negative]))) + 1.0
    u = ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2
    return float(u / (len(positive) * len(negative)))


def anticipation_auc(times: np.ndarray, risk: np.ndarray, reports: np.ndarray, horizon: float = 30.0) -> float:
    labels = np.array([np.any((reports > t) & (reports <= t + horizon)) for t in times])
    return auc(risk, labels)
