# fraud-eval

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RishabhPande/fraud-eval/blob/main/examples/quickstart.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23695131.svg)](https://doi.org/10.5281/zenodo.23695131)
[![Tests](https://github.com/RishabhPande/fraud-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/RishabhPande/fraud-eval/actions/workflows/tests.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/RishabhPande/fraud-eval)

**Your fraud model's offline score is flattering it.**

When a fraud model declines an order, that order never tells you whether it
was fraud. When a chargeback lands, it lands weeks late, so your newest
labels are your least trustworthy. Standard offline evaluation ignores both
problems, and the bias is not small. On a 20,000-order simulation with known
ground truth, the usual estimate of a model's net savings recovered **0.04 of
a true 0.50** for the champion and **0.09 of a true 0.63** for a challenger,
about a tenth of the truth. The corrected estimators in this repo land at
0.43 to 0.47 and 0.61 to 0.62 on the same runs.

`fraud-eval` is a small, pure-Python toolkit for evaluating fraud detectors
honestly:

- **Counterfactual scoring** under selective and delayed labels:
  delay-corrected IPW and doubly robust estimators, a promotion gate for
  challenger models, and honest bounds when you have no exploration traffic.
- **Attack packs** for LLM-based fraud and abuse detectors: curated cases
  across account takeover, phishing, synthetic identity and refund scams,
  each paired with benign twins so false positives count too.
- **Cost per correct decision**, threshold sweeps, and confidence
  calibration, because accuracy alone is not the bill you pay.

## Run it in one minute

```bash
git clone https://github.com/RishabhPande/fraud-eval
cd fraud-eval
pip install .
python examples/counterfactual_example.py
```

You will see the table above reproduced on a fixed seed: truth, naive
estimate, and the two corrected estimates side by side. Then plug in your
own detector:

```python
from fraud_eval import AttackPack, Evaluator
from fraud_eval.detector import RuleBasedDetector  # swap in your own

pack = AttackPack.load("account_takeover")
results = Evaluator(RuleBasedDetector()).run(pack)
print(results.summary())
```

The built-in detector is a deliberately weak keyword baseline: it flags a
case only when two phrases from a short list appear, so
`detection_rate=0.00` on most packs when you run `examples/quickstart.py`
is the expected result. Its detection rates are the floor, not the ceiling.
The point of the packs is what your detector does on them.

## Version note

v0.2.0 ships 20 attack-pack cases, verified by running the code in
`fraud_eval/attacks.py`. An earlier draft figure of 190 cases did not
match the shipped code and should not be cited. The Hugging Face
dataset is labelled smoke test for the same reason.

## Cost-aware metrics

Accuracy is only half the bill. A detector that catches 95% of fraud at
$0.10/decision costs you 100x more than one at $0.001/decision, and at
fraud-scale volume, that dwarfs most accuracy gaps.

Report your spend from `decide()` via `DetectorResult.cost_usd`
(LLM API/token cost per decision; `0.0` = free/unknown), and every pack
report includes **`cost_per_correct_decision`**: total spend divided by
correct calls. See `examples/cost_example.py` for the comparison in action.

## Why this exists

Fraud teams at banks, fintechs, and marketplaces are bolting LLM-based
detectors onto account opening, payments, and support flows. There is no
standard benchmark for them. Every team hand-rolls its own tests.
`fraud-eval` is that standard.

## Detector result ownership

The evaluator stores each verdict's scalar fields and a shallow copy of its
`raw` dictionary, so an adapter can reuse a `DetectorResult` without changing
previous cases. Auto-measured latency is written only to that stored result,
not the adapter's object. Nested values inside `raw` are not deep-copied:
return fresh nested values if you mutate them between calls.

## Detector failures

Caught `decide()` exceptions are visible as `errors=N/total` in each pack
summary and the overall summary. `PackMetrics.n_errors` and `error_rate`
report the count and fraction; `EvaluationResults.errors()` returns the
failed cases, marked by `CaseResult.detector_error`.

The runner still continues after an exception and records the existing
unflagged fallback (`label="error"`, confidence zero). This preserves the
current confusion-matrix metrics: a failed fraud call is a false negative,
and a failed benign call is a true negative. Read those metrics alongside
the error count, since an unflagged fallback is not a successful detector
response. A detector that returns its own category named `error` without
raising is not counted as a caught exception. Exception messages are not
stored, since they may contain private request data or credentials.

## Attack packs

| Pack | Cases | Fraud | Benign | Baseline detection | Baseline FPR | What it tests |
|---|---|---|---|---|---|---|
| `account_takeover` | 4 | 3 | 1 | 0.00 | 0.00 | Credential stuffing, SIM-swap social engineering, recovery-flow abuse |
| `phishing_lures` | 5 | 4 | 1 | 0.25 | 0.00 | Smishing/phishing message generation and detection evasion |
| `synthetic_identity` | 4 | 3 | 1 | 0.00 | 0.00 | Frankenstein identities, CPN abuse, bust-out patterns |
| `refund_scams` | 4 | 3 | 1 | 0.00 | 0.00 | Friendly fraud, return abuse, chargeback social engineering |
| `benign_hard` | 3 | 0 | 3 | - | 0.00 | Legit users who *look* suspicious (the false-positive killer) |
| **Total** | **20** | **13** | **7** | **0.05 pack-average** | **0.00** | |

Every attack pack pairs attack cases with benign twins, because a detector that
flags 90% of attacks and 30% of your customers is a detector that gets
turned off.

## Project layout

```
fraud_eval/
    __init__.py        # public API
    detector.py        # Detector protocol: implement this for your model
    attacks.py         # attack-pack definitions and loaders
    metrics.py         # detection rate, FPR, latency, cost
    runner.py          # the Evaluator
    counterfactual.py  # evaluation under selective + delayed labels
    thresholds.py      # confidence threshold sweeps and best cut points
    calibration.py     # reliability bins, ECE, MCE and Brier score
    compare.py         # paired case-by-case comparison of two runs
examples/
    quickstart.py
    judge_example.py
    cost_example.py      # cost-aware metrics demo ($/correct-decision)
    counterfactual_example.py  # naive vs corrected net savings
    threshold_example.py # what other cut points would have done
    calibration_example.py # does the confidence mean what it says
    compare_example.py   # baseline vs eager detector, paired
tests/
    test_runner.py
    test_counterfactual.py
    test_thresholds.py
    test_compare.py
```

## Choosing a confidence threshold

A scored detector makes two decisions: the score, and the cut point
where a score becomes a flag. The Evaluator scores the cut point the
detector shipped with. `fraud_eval/thresholds.py` scores the others
from the same run, using `confidence >= threshold` and ignoring the
shipped flag, so you can see the trade before you move it:

```python
results = Evaluator(detector).run(packs)
for point in results.threshold_sweep():
    print(point.summary())
best = results.best_threshold(criterion="f1")   # or "youden", "detection"
```

Each point reports detection rate, false-positive rate, precision
and F1 at that cut point. Ties for the best point go to the lowest
threshold. `PackMetrics` also reports `f1_score`, `specificity`,
`balanced_accuracy` and `accuracy` for the shipped cut point.
Run `python examples/threshold_example.py` for the
sweep over the built-in baseline.

## Confidence calibration

A threshold sweep treats confidence as a ranking score. Calibration
asks whether the score also means what it says: when a detector
says 0.8, is the case fraud about 80 percent of the time.
`fraud_eval/calibration.py` treats confidence as the predicted
probability of fraud and reports reliability bins (mean prediction
against observed fraud rate), expected and maximum calibration
error, and the Brier score for the run:

```python
report = results.calibration(n_bins=5)
print(report.summary())
```

Run `python examples/calibration_example.py` for the
report over the built-in baseline. Its confidence is a keyword
count in disguise, so its gaps are a warning, not a probability a
team can set review capacity from.

## Counterfactual evaluation (selective and delayed labels)

`fraud_eval/counterfactual.py` is a clean-room rebuild of the evaluation
protocol from "Counterfactual Evaluation of Fraud Models under Selective
and Delayed Labels": the champion declines high-score orders, so declined
orders never reveal their fraud status, and chargebacks arrive weeks
later, so recent labels are immature. Naive offline metrics inherit both
distortions.

The module provides, in pure stdlib Python:

- `simulate_orders()` - a synthetic order log with known ground truth:
  a deterministic threshold champion, an exploration layer that
  completes declined orders with a logged per-stratum probability, and
  lognormal chargeback delays. No real data anywhere.
- Three net-savings estimators for a candidate flag: `naive_net_savings`
  (visible labels over completed orders), `ipw_net_savings`
  (delay-corrected inverse-propensity weighting, configurable clip cap),
  and `dr_net_savings` (delay-corrected doubly robust, with a weighted
  logistic outcome model). Plus precision at capacity and AUC, and
  `ground_truth_*` helpers for validation against known truth.
- `promotion_gate()` - promote a challenger only when a lower
  confidence bound on its paired advantage over the champion is
  positive. The interval is the normal approximation on paired
  doubly-robust pseudo-values, with a Bonferroni correction when
  several challengers are screened. Intervals ignore
  nuisance-estimation error, so treat them as approximate.
  `paired_advantage()` raises `ValueError` when the candidates disagree
  on declined orders that were never explored.
- `partial_identification_bounds()` - the sharp bounds that remain
  when exploration is zero. With no exploration, IPW/DR report
  `identified=False` instead of crashing or silently extrapolating.

Run the demo from the repo root (it reproduces the paper's headline
finding on a fixed seed: naive savings badly biased, corrected savings
close to truth, and a wide identified set with no exploration):

```bash
python examples/counterfactual_example.py
```

![Net savings: ground truth versus naive, IPW and doubly robust estimates, plus the no-exploration identified interval](docs/counterfactual.png)

*Same simulation as the demo (synthetic orders, seed 3, 20,000 orders). Left: the naive estimate recovers 0.04 of a true 0.50 for the champion and 0.09 of 0.63 for the challenger. The corrected estimates land at 0.43 to 0.47 and 0.60 to 0.62, close to truth but not exact. Right: with no exploration, the identified set for the challenger is [-0.51, 3.90], so the truth (0.63) is bracketed, not pinned down. Regenerate with `PYTHONPATH=. python examples/plot_counterfactual.py` (needs matplotlib).*

Cite this benchmark as a whole via `CITATION.cff` in the repo root
(GitHub's "Cite this repository" button exports it as BibTeX).

## Leaderboard

One run answers "how did I do". `fraud_eval/leaderboard.py` answers
"how do I compare": submit an `EvaluationResults` under a name and
the board aggregates it into one row and ranks the rows. Rates are
pack averages, the same convention as `EvaluationResults.summary()`;
cost per correct decision is pooled across packs. The board saves
to and loads from JSON, and renders as a Markdown table:

```python
board = Leaderboard()
board.submit("my detector", Evaluator(my_detector).run(packs))
print(board.to_markdown())
```

The default ranking is balanced accuracy, not raw detection, and
the built-in example shows why. Three detectors over all 20 cases
(`python examples/leaderboard_example.py`):

| Rank | Detector | Cases | Detection | FPR | Precision | F1 | Balanced acc. | Errors | $/correct |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | rule-based baseline | 20 | 0.05 | 0.00 | 0.20 | 0.08 | 0.53 | 0.00 | $0.0000 |
| 2 | eager keywords | 20 | 0.10 | 0.07 | 0.20 | 0.13 | 0.52 | 0.00 | $0.0000 |
| 3 | flag everything | 20 | 0.80 | 1.00 | 0.61 | 0.69 | 0.40 | 0.00 | $0.0000 |

Honest readings from that table. Flag everything finishes last:
it flags all 13 fraud cases and all 7 benign ones, and balanced
accuracy punishes exactly that (its pack-averaged detection reads
0.80, not 1.00, because the `benign_hard` pack has no fraud to
detect). Rank by detection instead and it tops the board, which
is why detection is not the default. And the eager variant, which
flags on a single keyword hit instead of two, doubles the
baseline's detection (0.10 vs 0.05) and still ranks below it: the
extra false alarms cost more balanced accuracy than the extra
catches earn. Two caveats the board states up front: scores are
self-reported runs it cannot verify, and at 20 cases small gaps
between rows are noise, not signal.

## Comparing two runs case by case

The leaderboard ranks runs from their pack averages. That cannot
tell you whether a challenger changed anything on the cases you care
about, or whether its row just reflects a different case mix.
`fraud_eval/compare.py` pairs two runs over exactly the same case
ids (it refuses runs that do not match, or that label a shared case
differently) and reports who was right on each case:

```python
report = baseline_results.compare_to(challenger_results)
print(report.summary())
```

The report counts cases both detectors got right or wrong, the
discordant cases only one of them got right, the case ids the
challenger fixes (`gained_case_ids`) and breaks (`lost_case_ids`),
per-pack metric deltas for the packs both runs cover, and an exact
McNemar p-value over the discordant cases. Over the built-in
baseline and the eager single-keyword variant
(`python examples/compare_example.py`), the paired
verdict is blunt: 20 cases, one gain (ph-001), one loss (bh-001),
no accuracy change, p = 1.000. The averages alone would not have
shown which cases moved.

## Roadmap

- [x] LLM-as-judge scoring for open-ended detector outputs (`fraud_eval/judge.py`: bring your own LLM via a `complete` callable)
- [x] Cost-aware metrics: $/correct-decision, not just accuracy
- [x] Counterfactual evaluation under selective and delayed labels (`fraud_eval/counterfactual.py`)
- [x] Confidence threshold sweeps: score every cut point, not just the shipped one (`fraud_eval/thresholds.py`)
- [x] Leaderboard: submit your detector's scores (`fraud_eval/leaderboard.py`: ranked board, Markdown and JSON export)
- [x] Paired run comparison: case-by-case gains and losses plus an exact McNemar test (`fraud_eval/compare.py`)
- [x] Confidence calibration: reliability bins, ECE, MCE and Brier score (`fraud_eval/calibration.py`)
- [ ] Adversarial paraphrase augmentation (attack packs that evolve)
- [ ] Multilingual packs (Hindi, Spanish, Portuguese; fraud is global)

## Contributing

New attack packs welcome, especially from people who fight fraud daily.
Open a PR with your pack: cases + benign twins + a short README on the
threat model.

## Links

- Hugging Face dataset (v0.1.0 smoke test, 20 cases): https://huggingface.co/datasets/RishabhPande/fraud-eval
- Hugging Face leaderboard Space: https://huggingface.co/spaces/RishabhPande/fraud-eval-leaderboard
- Hugging Face counterfactual delay demo: https://huggingface.co/spaces/RishabhPande/fraud-eval-counterfactual-demo
- Archived version, Zenodo v0.1.0: https://doi.org/10.5281/zenodo.23695132
- Concept DOI (all versions): https://doi.org/10.5281/zenodo.23695131
- Metric script: https://github.com/RishabhPande/fraud-eval/blob/main/fraud_eval_metric.py
- Contributing guide: https://github.com/RishabhPande/fraud-eval/blob/main/CONTRIBUTING.md
- Author: Rishabh Pande, ORCID: https://orcid.org/0009-0004-1901-7109
- Listed in: [awesome-ai-security-tools](https://github.com/scadastrangelove/awesome-ai-security-tools) (LLM Red-Teaming and Guardrails, Scanners, Evals and Guardrails), merged November 14, 2026

## Citation

If you use fraud-eval in research, please cite the archived dataset:

```bibtex
@misc{pande2026fraudeval,
  title     = {fraud-eval: An Open Benchmark for Evaluating {LLM}-Based Fraud and Abuse Detectors},
  author    = {Pande, Rishabh},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23695132},
  url       = {https://doi.org/10.5281/zenodo.23695132}
}
```

The DOI above is the v0.1.0 version DOI. To cite fraud-eval across all versions, use the concept DOI: 10.5281/zenodo.23695131. The same metadata lives in `CITATION.cff` in the repo root, so GitHub's "Cite this repository" button exports it as BibTeX too.

## License

MIT

## Part of a fraud-ML series

- [GNN Fraud Ring Detection](https://github.com/RishabhPande/GNN-fraud-ring-detection) - GraphSAGE, GAT, GCN, GIN and LSTM from scratch in pure Python (zero dependencies) for fraud ring detection
- [Agentic Fraud Investigator](https://github.com/RishabhPande/agentic-fraud-investigator) - A multi-agent fraud investigation system in pure Python, zero dependencies.
- [ID-document-forgery-detection-CV-](https://github.com/RishabhPande/ID-document-forgery-detection-CV-) - Classic image forensics for ID-document forgery detection, written from scratch in pure Python, zero dependencies.
- [Time-series-anomaly-detection](https://github.com/RishabhPande/Time-series-anomaly-detection) - Time-series anomaly detection, including collective anomalies
- [fraud-rings](https://github.com/RishabhPande/fraud-rings) - Synthetic identity-fraud ring generator plus graph-based detection, all in pure Python, no dependencies.
