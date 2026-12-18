"""Calibration demo: does the baseline confidence mean what it says.

Run from the repo root:

    PYTHONPATH=. python examples/calibration_example.py
"""

from fraud_eval import AttackPack, Evaluator
from fraud_eval.detector import RuleBasedDetector

PACKS = [
    "account_takeover",
    "phishing_lures",
    "synthetic_identity",
    "refund_scams",
    "benign_hard",
]


def main() -> None:
    packs = [AttackPack.load(name) for name in PACKS]
    results = Evaluator(RuleBasedDetector()).run(packs)
    report = results.calibration(n_bins=5)
    print(report.summary())
    print()
    print(
        "Reading it: the baseline confidence is a keyword count in "
        "disguise, so treat the gaps above as a warning, not a "
        "probability you can set review capacity from."
    )


if __name__ == "__main__":
    main()
