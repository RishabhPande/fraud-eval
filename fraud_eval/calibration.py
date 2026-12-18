"""Confidence calibration: does 0.8 mean fraud 80 percent of the time.

A threshold sweep treats confidence as a ranking score. Calibration
asks a different question: when a detector says 0.8, is the case
actually fraud about 80 percent of the time. A detector can rank
well and still be badly calibrated, and that matters in production
because teams set review capacity, step-up friction, and loss
reserves from the score itself, not just from its ordering.

This module treats ``confidence`` as the predicted probability of
fraud, the same reading ``fraud_eval.thresholds`` uses when it
flags at ``confidence >= threshold``. It reports:

- reliability bins: cases grouped by predicted probability, with
  the mean prediction and the observed fraud rate side by side,
- expected calibration error (ECE): the case-weighted mean gap
  between prediction and observed rate across bins,
- maximum calibration error (MCE): the largest bin gap, and
- Brier score: the mean squared gap between the prediction and
  the actual outcome for each case, which rewards both sharp and
  honest scores and is 0.0 only for perfect confident predictions.

Empty bins are kept in the report so a caller can draw the full
reliability diagram without guessing which ranges had no cases.
Their gap is 0.0 and they contribute nothing to ECE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real


def _check_confidence(value) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError("confidence must be a finite real number between 0 and 1")
    return float(value)


def _check_n_bins(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
        raise ValueError("n_bins must be an integer between 1 and 100")
    return value


@dataclass
class CalibrationBin:
    """Cases whose predicted probability falls in one range."""

    lower: float
    upper: float
    n_cases: int = 0
    avg_confidence: float = 0.0
    fraud_rate: float = 0.0

    @property
    def gap(self) -> float:
        """Absolute gap between mean prediction and observed rate."""
        if not self.n_cases:
            return 0.0
        return abs(self.avg_confidence - self.fraud_rate)

    def summary(self) -> str:
        return (
            f"[{self.lower:.2f}, {self.upper:.2f}] cases={self.n_cases} "
            f"avg_confidence={self.avg_confidence:.2f} "
            f"fraud_rate={self.fraud_rate:.2f} gap={self.gap:.2f}"
        )


@dataclass
class CalibrationReport:
    """Calibration scores and bins for one run."""

    n_cases: int
    expected_calibration_error: float
    maximum_calibration_error: float
    brier_score: float
    bins: list[CalibrationBin] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"cases={self.n_cases} "
            f"ece={self.expected_calibration_error:.4f} "
            f"mce={self.maximum_calibration_error:.4f} "
            f"brier={self.brier_score:.4f}"
        ]
        lines.extend(b.summary() for b in self.bins if b.n_cases)
        return "\n".join(lines)


def calibration_report(case_results, n_bins: int = 10) -> CalibrationReport:
    """Build a calibration report from case results.

    ``case_results`` is a list of objects with ``label`` (True for
    fraud) and ``result.confidence``, the shape of
    ``EvaluationResults.case_results``. Raises ValueError on a bad
    bin count or a confidence that is not a finite real in [0, 1].
    An empty run reports zero scores and all-empty bins.
    """
    n_bins = _check_n_bins(n_bins)
    cases = list(case_results)
    bins = [
        CalibrationBin(lower=i / n_bins, upper=(i + 1) / n_bins)
        for i in range(n_bins)
    ]
    sums = [0.0] * n_bins
    frauds = [0] * n_bins
    brier_total = 0.0
    for case in cases:
        confidence = _check_confidence(case.result.confidence)
        outcome = 1.0 if case.label else 0.0
        brier_total += (confidence - outcome) ** 2
        index = min(int(confidence * n_bins), n_bins - 1)
        bins[index].n_cases += 1
        sums[index] += confidence
        frauds[index] += int(bool(case.label))
    for i, bucket in enumerate(bins):
        if bucket.n_cases:
            bucket.avg_confidence = sums[i] / bucket.n_cases
            bucket.fraud_rate = frauds[i] / bucket.n_cases
    n_cases = len(cases)
    ece = (
        sum(b.gap * b.n_cases for b in bins) / n_cases if n_cases else 0.0
    )
    mce = max((b.gap for b in bins), default=0.0)
    brier = brier_total / n_cases if n_cases else 0.0
    return CalibrationReport(
        n_cases=n_cases,
        expected_calibration_error=ece,
        maximum_calibration_error=mce,
        brier_score=brier,
        bins=bins,
    )


def reliability_bins(case_results, n_bins: int = 10) -> list[CalibrationBin]:
    """The bins from a calibration report, empty bins included."""
    return calibration_report(case_results, n_bins=n_bins).bins


def expected_calibration_error(case_results, n_bins: int = 10) -> float:
    """Case-weighted mean calibration gap across bins."""
    return calibration_report(
        case_results, n_bins=n_bins
    ).expected_calibration_error


def brier_score(case_results) -> float:
    """Mean squared gap between predicted probability and outcome."""
    return calibration_report(case_results).brier_score
