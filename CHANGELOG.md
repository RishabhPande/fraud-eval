# Changelog

All notable changes to fraud-eval will be documented here.

## [Unreleased]

### Fixed
- A judge call that raises, or replies without a readable score, is now
  marked as a judge error and left out of the averages. It used to count
  as a wrong verdict by the detector. JudgeSummary reports n_errors.
- Judge replies such as `**SCORE:** 2` are read; `SCORE: 10` is not
  read as 1.
- `fraud_eval.__version__` now says 0.2.0, matching the package.

## [0.2.0] - 2026-12-25

### Added
- Confidence calibration (fraud_eval/calibration.py): reliability
  bins, expected and maximum calibration error, and Brier score,
  treating confidence as the predicted probability of fraud.
  Available as calibration_report(...),
  EvaluationResults.calibration(...), and a demo in
  examples/calibration_example.py.
- Paired run comparison (fraud_eval/compare.py): compare two runs
  over exactly the same case ids, with gained and lost case ids,
  per-pack metric deltas, and an exact McNemar p-value over the
  discordant cases. Available as compare_runs(...) and as
  EvaluationResults.compare_to(...), with a demo in
  examples/compare_example.py.
- Confidence threshold sweeps (fraud_eval/thresholds.py): score
  every cut point from the same run, with best-threshold selection
  by F1, Youden, or detection. Shipped on main Dec 2, 2026, recorded
  here because it never got a changelog entry.
- Leaderboard (fraud_eval/leaderboard.py): submit named runs,
  rank them, and export Markdown or JSON. Shipped on main Dec 7,
  2026, recorded here because it never got a changelog entry.

### Changed
- README now leads with the counterfactual result and a one-minute
  install-and-run path (pip install . from a clone). Version aligned
  at 0.2.0 across pyproject and this changelog; the v1.0.0 GitHub
  release from Oct 20, 2026 was superseded by v0.1.0 on Oct 27, 2026
  and the 0.x line is the canonical one.

## [0.1.0] - 2026-10-27

### Corrected — 2026-10-27
- **Case counts: 20, not 190.** An earlier version of the README and the
  benchmark paper draft stated 40 / 40 / 30 / 30 / 50 cases per pack
  (190 total). That figure did not match the code shipped in v0.1.0.
  Verified by running `fraud_eval/attacks.py` and the evaluator on
  2026-10-27: account_takeover 4, phishing_lures 5, synthetic_identity 4,
  refund_scams 4, benign_hard 3 — total 20 cases, 13 fraud, 7 benign.
  Do not use the 190 figure for v0.1.0. The 190-case benchmark paper
  version is separate, pending pack expansion and re-verification.
- **Quickstart example removed.** The earlier README quickstart output
  (detection rate 0.83, false-positive rate 0.04, average latency 312 ms)
  did not match any measured run and is removed. The measured
  rule-based baseline is: account_takeover 0.00 / 0.00,
  phishing_lures 0.25 / 0.00, synthetic_identity 0.00 / 0.00,
  refund_scams 0.00 / 0.00, benign_hard false-positive rate 0.00,
  pack-average detection 0.05.

### Added
- Hugging Face dataset (v0.1.0 smoke test, 20 cases):
  https://huggingface.co/datasets/RishabhPande/fraud-eval
- Hugging Face leaderboard Space (smoke test, with results table):
  https://huggingface.co/spaces/RishabhPande/fraud-eval-leaderboard
- Hugging Face counterfactual delay demo:
  https://huggingface.co/spaces/RishabhPande/fraud-eval-counterfactual-demo
- Hugging Face detector arena:
  https://huggingface.co/spaces/RishabhPande/fraud-eval-arena
- Hugging Face curriculum Collection:
  https://huggingface.co/collections/RishabhPande/how-to-evaluate-fraud-detectors
- Metric script (`fraud_eval_metric.py`), contribution guide
  (`CONTRIBUTING.md`), and Colab quickstart notebook
  (`examples/hf_dataset_quickstart.ipynb`).

### Notes
- v0.1.0 is a smoke test. The benchmark paper version (190 cases) is
  not yet released; its counts will be verified by running the code
  before any claim is made.
