"""Choose the alarm threshold and report results."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score, precision_score, recall_score


def best_threshold(labels, scores) -> float:
    """The threshold with the highest F2, which counts a missed failure more than a false alarm."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    results = [fbeta_score(labels, scores >= t, beta=2, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(results))])


def report(labels, scores, threshold: float) -> dict:
    alarms = np.asarray(scores) >= threshold
    healthy, false_alarms, missed, caught = confusion_matrix(labels, alarms, labels=[0, 1]).ravel()
    return {
        "recall": round(float(recall_score(labels, alarms, zero_division=0)), 4),
        "precision": round(float(precision_score(labels, alarms, zero_division=0)), 4),
        "f2": round(float(fbeta_score(labels, alarms, beta=2, zero_division=0)), 4),
        "average_precision": round(float(average_precision_score(labels, scores)), 4),
        "failures_caught": int(caught),
        "failures_missed": int(missed),
        "false_alarms": int(false_alarms),
        "healthy_passed": int(healthy),
    }
