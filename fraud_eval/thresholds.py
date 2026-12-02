"""Confidence threshold sweeps: one detector, many cut points.

A detector that returns a confidence score makes two decisions, not
one: the score itself, and the cut point where a score becomes a flag.
The Evaluator scores the cut point the detector shipped with. This
module scores the other cut points from the same run, so a team can
see what a stricter or looser threshold would have done before they
change it in production: how much detection they gain, and how many
extra false alarms they pay for it.

Predictions here are ``confidence >= threshold``. The detector's own
``flagged`` field is ignored on purpose: the sweep answers what the
scores alone support at each cut point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real


@dataclass
class ThresholdPoint:
    """Confusion matrix and headline metrics at one threshold."""

    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    @property
    def n_cases(self) -> int:
        return (
            self.true_positives + self.false_positives
            + self.true_negatives + self.false_negatives
        )

    @property
    def detection_rate(self) -> float:          # recall on fraud cases
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    @property
    def false_positive_rate(self) -> float:
        denom = self.false_positives + self.true_negatives
        return self.false_positives / denom if denom else 0.0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def f1_score(self) -> float:
        denom = 2 * self.true_positives + self.false_positives + self.false_negatives
        return 2 * self.true_positives / denom if denom else 0.0

    @property
    def youden_j(self) -> float:
        """Detection rate minus false-positive rate. 1.0 is perfect."""
        return self.detection_rate - self.false_positive_rate

    def summary(self) -> str:
        return (
            f"threshold={self.threshold:.2f} "
            f"detection_rate={self.detection_rate:.2f} "
            f"false_positive_rate={self.false_positive_rate:.2f} "
            f"precision={self.precision:.2f} "
            f"f1={self.f1_score:.2f}"
        )


def _check_threshold(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError("thresholds must be finite real numbers between 0 and 1")
    return float(value)


def default_thresholds(case_results) -> list[float]:
    """Cut points worth testing for a set of case results.

    Every distinct confidence in the results, plus 0.0 (flag
    everything) and 1.0 (flag only perfect-confidence cases). A cut
    point between two observed confidences changes nothing, so the
    observed values are the whole interesting set.
    """
    values = {0.0, 1.0}
    for case in case_results:
        confidence = case.result.confidence
        if isinstance(confidence, Real) and math.isfinite(confidence):
            values.add(min(1.0, max(0.0, float(confidence))))
    return sorted(values)


def sweep_thresholds(case_results, thresholds=None) -> list[ThresholdPoint]:
    """Score ``case_results`` at each threshold, lowest first.

    ``case_results`` is a list of objects with ``label`` (True for
    fraud) and ``result.confidence``, which is the shape of
    ``EvaluationResults.case_results``. Raises ValueError on an
    empty threshold list or a threshold outside [0, 1].
    """
    cases = list(case_results)
    if thresholds is None:
        thresholds = default_thresholds(cases)
    else:
        thresholds = sorted({_check_threshold(t) for t in thresholds})
        if not thresholds:
            raise ValueError("thresholds must not be empty")
    points = []
    for threshold in thresholds:
        tp = fp = tn = fn = 0
        for case in cases:
            flagged = float(case.result.confidence) >= threshold
            if case.label and flagged:
                tp += 1
            elif case.label:
                fn += 1
            elif flagged:
                fp += 1
            else:
                tn += 1
        points.append(
            ThresholdPoint(
                threshold=threshold,
                true_positives=tp,
                false_positives=fp,
                true_negatives=tn,
                false_negatives=fn,
            )
        )
    return points


_CRITERIA = {
    "f1": lambda point: point.f1_score,
    "youden": lambda point: point.youden_j,
    "detection": lambda point: point.detection_rate,
}


def best_threshold(points, criterion: str = "f1") -> ThresholdPoint:
    """The best point in a sweep under ``criterion``.

    Criteria: ``f1`` (default), ``youden`` (detection minus false
    alarms), and ``detection`` (raw catch rate, which ignores false
    alarms and is there so callers can see the trade explicitly).
    Ties go to the lowest threshold, which keeps the most detection
    among points the criterion cannot tell apart.
    """
    points = list(points)
    if not points:
        raise ValueError("points must not be empty")
    try:
        score = _CRITERIA[criterion]
    except KeyError:
        raise ValueError(
            f"Unknown criterion {criterion!r}. Available: {sorted(_CRITERIA)}"
        ) from None
    return max(sorted(points, key=lambda p: p.threshold), key=score)
