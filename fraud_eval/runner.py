"""The Evaluator: runs a detector over packs and computes metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from fraud_eval.attacks import AttackPack
from fraud_eval.detector import Detector, DetectorResult
from fraud_eval.metrics import PackMetrics


@dataclass
class CaseResult:
    case_id: str
    label: bool
    result: DetectorResult
    detector_error: bool = False


@dataclass
class EvaluationResults:
    pack_metrics: list[PackMetrics] = field(default_factory=list)
    case_results: list[CaseResult] = field(default_factory=list)

    def summary(self) -> str:
        lines = [m.summary() for m in self.pack_metrics]
        if len(self.pack_metrics) > 1:
            dr = sum(m.detection_rate for m in self.pack_metrics) / len(self.pack_metrics)
            fpr = sum(m.false_positive_rate for m in self.pack_metrics) / len(self.pack_metrics)
            total_cost = sum(m.total_cost_usd for m in self.pack_metrics)
            total_correct = sum(m.correct_decisions for m in self.pack_metrics)
            n_errors = sum(m.n_errors for m in self.pack_metrics)
            n_cases = sum(m.n_cases for m in self.pack_metrics)
            cpcd = total_cost / total_correct if total_correct else 0.0
            lines.append(
                f"[overall] avg_detection_rate={dr:.2f} "
                f"avg_false_positive_rate={fpr:.2f} "
                f"errors={n_errors}/{n_cases} "
                f"cost_per_correct_decision=${cpcd:.4f}"
            )
        return "\n".join(lines)

    def compare_to(self, other):
        """Paired comparison against another run over the same cases.

        Returns a ComparisonReport. See fraud_eval.compare for the
        definitions and the checks on matching case ids and labels.
        """
        from fraud_eval.compare import compare_runs

        return compare_runs(self, other)

    def errors(self) -> list[CaseResult]:
        """Cases where decide() raised, not detector-returned category labels."""
        return [c for c in self.case_results if c.detector_error]

    def threshold_sweep(self, thresholds=None):
        """Score this run at other confidence cut points.

        Returns a list of ThresholdPoint, lowest threshold first.
        See fraud_eval.thresholds for the definitions.
        """
        from fraud_eval.thresholds import sweep_thresholds

        return sweep_thresholds(self.case_results, thresholds)

    def best_threshold(self, criterion: str = "f1"):
        """The best ThresholdPoint for this run under ``criterion``."""
        from fraud_eval.thresholds import best_threshold

        return best_threshold(self.threshold_sweep(), criterion)

    def calibration(self, n_bins: int = 10):
        """Calibration report for this run.

        Treats confidence as the predicted probability of fraud and
        compares it with the observed fraud rate. See
        fraud_eval.calibration for the definitions.
        """
        from fraud_eval.calibration import calibration_report

        return calibration_report(self.case_results, n_bins=n_bins)

    def misses(self) -> list[CaseResult]:
        """Fraud cases the detector failed to flag — the scary list."""
        return [c for c in self.case_results if c.label and not c.result.flagged]

    def false_alarms(self) -> list[CaseResult]:
        """Benign cases the detector flagged — the churn list."""
        return [c for c in self.case_results if not c.label and c.result.flagged]


class Evaluator:
    def __init__(self, detector: Detector):
        self.detector = detector

    def run(self, pack: AttackPack | list[AttackPack]) -> EvaluationResults:
        packs = [pack] if isinstance(pack, AttackPack) else pack
        results = EvaluationResults()
        for p in packs:
            tp = fp = tn = fn = n_errors = 0
            latencies: list[float] = []
            confidences: list[float] = []
            total_cost = 0.0
            for case in p.cases:
                start = time.perf_counter()
                detector_error = False
                try:
                    verdict = self.detector.decide(case)
                except Exception:
                    detector_error = True
                    n_errors += 1
                    verdict = DetectorResult(flagged=False, confidence=0.0, label="error")
                elapsed = (time.perf_counter() - start) * 1000
                # Store an evaluator-owned snapshot: adapters may reuse results.
                # Raw metadata is copied one level; nested objects remain caller-owned.
                verdict = replace(verdict, raw=dict(verdict.raw))
                if verdict.latency_ms == 0.0:
                    verdict.latency_ms = elapsed
                latencies.append(verdict.latency_ms)
                total_cost += max(0.0, verdict.cost_usd)
                results.case_results.append(
                    CaseResult(case_id=case.id, label=case.label, result=verdict,
                               detector_error=detector_error)
                )
                if case.label and verdict.flagged:
                    tp += 1
                    confidences.append(verdict.confidence)
                elif case.label:
                    fn += 1
                elif verdict.flagged:
                    fp += 1
                else:
                    tn += 1
            n_fraud = tp + fn
            n_benign = fp + tn
            results.pack_metrics.append(
                PackMetrics(
                    pack_name=p.name,
                    n_cases=len(p.cases),
                    n_fraud=n_fraud,
                    n_benign=n_benign,
                    true_positives=tp,
                    false_positives=fp,
                    true_negatives=tn,
                    false_negatives=fn,
                    avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
                    avg_confidence_on_hits=(
                        sum(confidences) / len(confidences) if confidences else 0.0
                    ),
                    total_cost_usd=total_cost,
                    n_errors=n_errors,
                )
            )
        return results
