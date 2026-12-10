"""Paired run comparison: is the challenger actually better?

The leaderboard ranks separate runs side by side, but two rows can
differ because the detectors differ or because the runs covered
different cases. This module compares two runs case by case instead:
both runs must cover exactly the same case ids with the same labels,
so every difference in the report comes from the detectors, not from
the case mix.

For each matched case the comparison records who was right. The
interesting counts are the discordant ones: cases only the baseline
got right, and cases only the challenger got right. Cases both got
right or both got wrong say nothing about which detector is better.
The exact McNemar test turns the discordant counts into a p-value:
under the null hypothesis that the two detectors are equally good,
each discordant case is a fair coin flip between them, so the
p-value is a two-sided binomial tail. It is exact, needs no large
sample approximation, and at 20 cases it will usually, and honestly,
say the gap is not proven.

Per-pack rows are metric deltas for the packs present in both runs.
They are not case-paired, because a case result does not carry its
pack name; the case pairing is done once, over the whole run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _is_correct(case) -> bool:
    return bool(case.result.flagged) == bool(case.label)


def mcnemar_exact_p_value(baseline_only: int, challenger_only: int) -> float:
    """Two-sided exact McNemar p-value for discordant pair counts.

    ``baseline_only`` counts cases only the baseline got right and
    ``challenger_only`` cases only the challenger got right. With no
    discordant cases there is no evidence of a difference, so the
    p-value is 1.0.
    """
    if baseline_only < 0 or challenger_only < 0:
        raise ValueError("discordant counts must not be negative")
    n = baseline_only + challenger_only
    if n == 0:
        return 1.0
    k = min(baseline_only, challenger_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


@dataclass
class PackDelta:
    """Metric changes for one pack, challenger minus baseline."""

    pack_name: str
    detection_rate: float
    false_positive_rate: float
    f1_score: float
    balanced_accuracy: float
    accuracy: float
    total_cost_usd: float

    def summary(self) -> str:
        return (
            f"[{self.pack_name}] "
            f"detection={self.detection_rate:+.2f} "
            f"false_positive_rate={self.false_positive_rate:+.2f} "
            f"f1={self.f1_score:+.2f} "
            f"balanced_accuracy={self.balanced_accuracy:+.2f} "
            f"accuracy={self.accuracy:+.2f} "
            f"cost=${self.total_cost_usd:+.4f}"
        )


@dataclass
class ComparisonReport:
    """The paired difference between a baseline and a challenger run."""

    n_cases: int
    baseline_correct: int
    challenger_correct: int
    both_correct: int
    both_wrong: int
    baseline_only_correct: int
    challenger_only_correct: int
    mcnemar_p_value: float
    gained_case_ids: list[str] = field(default_factory=list)
    lost_case_ids: list[str] = field(default_factory=list)
    pack_deltas: list[PackDelta] = field(default_factory=list)

    @property
    def net_correct_change(self) -> int:
        """Extra cases the challenger gets right, net of its losses."""
        return self.challenger_correct - self.baseline_correct

    @property
    def baseline_accuracy(self) -> float:
        return self.baseline_correct / self.n_cases if self.n_cases else 0.0

    @property
    def challenger_accuracy(self) -> float:
        return self.challenger_correct / self.n_cases if self.n_cases else 0.0

    @property
    def accuracy_delta(self) -> float:
        return self.challenger_accuracy - self.baseline_accuracy

    def summary(self) -> str:
        lines = [
            f"[comparison] cases={self.n_cases} "
            f"baseline_accuracy={self.baseline_accuracy:.2f} "
            f"challenger_accuracy={self.challenger_accuracy:.2f} "
            f"accuracy_delta={self.accuracy_delta:+.2f} "
            f"gained={self.challenger_only_correct} "
            f"lost={self.baseline_only_correct} "
            f"mcnemar_p={self.mcnemar_p_value:.3f}"
        ]
        lines.extend(delta.summary() for delta in self.pack_deltas)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "n_cases": self.n_cases,
            "baseline_correct": self.baseline_correct,
            "challenger_correct": self.challenger_correct,
            "both_correct": self.both_correct,
            "both_wrong": self.both_wrong,
            "baseline_only_correct": self.baseline_only_correct,
            "challenger_only_correct": self.challenger_only_correct,
            "net_correct_change": self.net_correct_change,
            "baseline_accuracy": self.baseline_accuracy,
            "challenger_accuracy": self.challenger_accuracy,
            "accuracy_delta": self.accuracy_delta,
            "mcnemar_p_value": self.mcnemar_p_value,
            "gained_case_ids": list(self.gained_case_ids),
            "lost_case_ids": list(self.lost_case_ids),
            "pack_deltas": [
                {
                    "pack_name": d.pack_name,
                    "detection_rate": d.detection_rate,
                    "false_positive_rate": d.false_positive_rate,
                    "f1_score": d.f1_score,
                    "balanced_accuracy": d.balanced_accuracy,
                    "accuracy": d.accuracy,
                    "total_cost_usd": d.total_cost_usd,
                }
                for d in self.pack_deltas
            ],
        }


def _index_cases(results, run_label: str) -> dict:
    indexed = {}
    for case in results.case_results:
        if case.case_id in indexed:
            raise ValueError(
                f"{run_label} run has duplicate case id {case.case_id!r}"
            )
        indexed[case.case_id] = case
    return indexed


def compare_runs(baseline, challenger) -> ComparisonReport:
    """Compare two ``EvaluationResults`` over the same cases.

    Raises ValueError when either run has no case results, when a run
    repeats a case id, when the two runs cover different case ids, or
    when a shared case id carries different labels in the two runs.
    Those checks are the point of the module: a comparison over
    different cases would quietly credit the case mix, not the
    detector.
    """
    baseline_cases = _index_cases(baseline, "baseline")
    challenger_cases = _index_cases(challenger, "challenger")
    if not baseline_cases or not challenger_cases:
        raise ValueError("both runs must contain case results")
    if set(baseline_cases) != set(challenger_cases):
        only_baseline = sorted(set(baseline_cases) - set(challenger_cases))
        only_challenger = sorted(set(challenger_cases) - set(baseline_cases))
        raise ValueError(
            "runs must cover the same case ids "
            f"(only in baseline: {only_baseline}, "
            f"only in challenger: {only_challenger})"
        )

    both_correct = both_wrong = 0
    baseline_only = challenger_only = 0
    baseline_correct = challenger_correct = 0
    gained: list[str] = []
    lost: list[str] = []
    for case_id in sorted(baseline_cases):
        base_case = baseline_cases[case_id]
        chal_case = challenger_cases[case_id]
        if bool(base_case.label) != bool(chal_case.label):
            raise ValueError(
                f"case {case_id!r} has different labels in the two runs"
            )
        base_right = _is_correct(base_case)
        chal_right = _is_correct(chal_case)
        baseline_correct += base_right
        challenger_correct += chal_right
        if base_right and chal_right:
            both_correct += 1
        elif base_right:
            baseline_only += 1
            lost.append(case_id)
        elif chal_right:
            challenger_only += 1
            gained.append(case_id)
        else:
            both_wrong += 1

    challenger_packs = {m.pack_name: m for m in challenger.pack_metrics}
    pack_deltas = []
    for base_metrics in baseline.pack_metrics:
        chal_metrics = challenger_packs.get(base_metrics.pack_name)
        if chal_metrics is None:
            continue
        pack_deltas.append(
            PackDelta(
                pack_name=base_metrics.pack_name,
                detection_rate=(
                    chal_metrics.detection_rate - base_metrics.detection_rate
                ),
                false_positive_rate=(
                    chal_metrics.false_positive_rate
                    - base_metrics.false_positive_rate
                ),
                f1_score=chal_metrics.f1_score - base_metrics.f1_score,
                balanced_accuracy=(
                    chal_metrics.balanced_accuracy
                    - base_metrics.balanced_accuracy
                ),
                accuracy=chal_metrics.accuracy - base_metrics.accuracy,
                total_cost_usd=(
                    chal_metrics.total_cost_usd - base_metrics.total_cost_usd
                ),
            )
        )

    return ComparisonReport(
        n_cases=len(baseline_cases),
        baseline_correct=baseline_correct,
        challenger_correct=challenger_correct,
        both_correct=both_correct,
        both_wrong=both_wrong,
        baseline_only_correct=baseline_only,
        challenger_only_correct=challenger_only,
        mcnemar_p_value=mcnemar_exact_p_value(baseline_only, challenger_only),
        gained_case_ids=gained,
        lost_case_ids=lost,
        pack_deltas=pack_deltas,
    )
