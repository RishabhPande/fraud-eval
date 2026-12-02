"""Show what other confidence cut points would have done.

Run from the repo root:

    PYTHONPATH=. python examples/threshold_example.py
"""

from fraud_eval import AttackPack, Evaluator
from fraud_eval.detector import RuleBasedDetector

packs = [AttackPack.load(name) for name in AttackPack.available()]
results = Evaluator(RuleBasedDetector()).run(packs)

print(results.summary())
print()
print("Threshold sweep over the same run:")
for point in results.threshold_sweep():
    print(" ", point.summary())
best = results.best_threshold()
print()
print(f"Best cut point by F1: {best.threshold:.2f} (f1={best.f1_score:.2f})")
print("The shipped detector flag is one cut point. The sweep shows the")
print("detection you would gain, and the false alarms you would pay,")
print("for moving it before you change anything in production.")
