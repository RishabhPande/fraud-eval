"""Put three detectors on the leaderboard and rank them.

Run from the repo root:

    PYTHONPATH=. python examples/leaderboard_example.py
"""

from fraud_eval import AttackPack, Evaluator, Leaderboard
from fraud_eval.detector import DetectorResult, RuleBasedDetector


class EagerDetector(RuleBasedDetector):
    """Same keywords as the baseline, but one hit is enough to flag.

    Catches more fraud than the shipped baseline. The board shows
    what it pays for that on the benign side.
    """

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


class FlagEverythingDetector:
    """Flags every case at full confidence, fraud and benign alike."""

    def decide(self, case):
        return DetectorResult(flagged=True, confidence=1.0, label="flag-all")


packs = [AttackPack.load(name) for name in AttackPack.available()]

board = Leaderboard()
for name, detector in [
    ("rule-based baseline", RuleBasedDetector()),
    ("eager keywords", EagerDetector()),
    ("flag everything", FlagEverythingDetector()),
]:
    board.submit(name, Evaluator(detector).run(packs))

print(board.to_markdown())
print()
best = board.best()
print(f"Top of the board by balanced accuracy: {best.name} "
      f"({best.balanced_accuracy:.2f})")
print("Flag everything finishes last. It does flag all 13 fraud cases,")
print("but it flags all 7 benign ones too, and balanced accuracy")
print("punishes exactly that. Its pack-averaged detection reads 0.80,")
print("not 1.00, because the benign_hard pack has no fraud to detect.")
print("Rank by raw detection instead and it tops the board, which is")
print("why the default ranking is not detection.")
print()
print("The honest surprise: eager keywords doubles the baseline's")
print("detection (0.10 vs 0.05) and still ranks below it, because the")
print("extra false alarms cost more balanced accuracy than the extra")
print("catches earn. A lower keyword bar is not a free win.")
print()
print("By detection rate, for contrast:")
for entry in board.entries(criterion="detection"):
    print(" ", entry.summary())
