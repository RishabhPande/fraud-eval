"""Compare two detectors case by case on the same packs.

Run from the repo root:

    PYTHONPATH=. python examples/compare_example.py
"""

from fraud_eval import AttackPack, Evaluator
from fraud_eval.detector import DetectorResult, RuleBasedDetector


class EagerDetector(RuleBasedDetector):
    """Same keywords as the baseline, but one hit is enough to flag."""

    def decide(self, case):
        verdict = super().decide(case)
        hits = verdict.raw["keyword_hits"]
        return DetectorResult(
            flagged=len(hits) >= 1,
            confidence=verdict.confidence,
            label="heuristic-eager",
            latency_ms=verdict.latency_ms,
            raw=verdict.raw,
        )


packs = [AttackPack.load(name) for name in AttackPack.available()]

baseline = Evaluator(RuleBasedDetector()).run(packs)
challenger = Evaluator(EagerDetector()).run(packs)

report = baseline.compare_to(challenger)
print(report.summary())
print()
print(f"Cases the challenger fixes: {report.gained_case_ids}")
print(f"Cases the challenger breaks: {report.lost_case_ids}")
print("The leaderboard ranks these two runs from their pack averages.")
print("This paired view says what changed on the same 20 cases, and the")
print("McNemar p-value says whether the discordant cases are more than")
print("a coin flip. At 20 cases, they usually are not, and the report")
print("says so instead of dressing a small gap up as a win.")
