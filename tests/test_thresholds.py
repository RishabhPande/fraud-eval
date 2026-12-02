import pytest

from fraud_eval import AttackPack, Evaluator, best_threshold, sweep_thresholds
from fraud_eval.detector import DetectorResult
from fraud_eval.metrics import PackMetrics
from fraud_eval.runner import CaseResult
from fraud_eval.thresholds import default_thresholds


def _case(case_id, label, confidence, flagged=None):
    if flagged is None:
        flagged = confidence >= 0.5
    return CaseResult(
        case_id=case_id,
        label=label,
        result=DetectorResult(flagged=flagged, confidence=confidence),
    )


# Fraud scores 0.9, 0.6, 0.3. Benign scores 0.7, 0.2, 0.1.
CASES = [
    _case("f1", True, 0.9),
    _case("f2", True, 0.6),
    _case("f3", True, 0.3),
    _case("b1", False, 0.7),
    _case("b2", False, 0.2),
    _case("b3", False, 0.1),
]


def test_sweep_counts_at_a_threshold():
    (point,) = sweep_thresholds(CASES, thresholds=[0.5])
    assert (point.true_positives, point.false_positives) == (2, 1)
    assert (point.true_negatives, point.false_negatives) == (2, 1)
    assert point.n_cases == 6
    assert point.detection_rate == pytest.approx(2 / 3)
    assert point.false_positive_rate == pytest.approx(1 / 3)
    assert point.precision == pytest.approx(2 / 3)
    assert point.f1_score == pytest.approx(2 / 3)
    assert point.youden_j == pytest.approx(1 / 3)
    assert "threshold=0.50" in point.summary()


def test_sweep_extremes_flag_everything_and_almost_nothing():
    points = sweep_thresholds(CASES, thresholds=[0.0, 1.0])
    assert points[0].true_positives == 3 and points[0].false_positives == 3
    assert points[0].detection_rate == 1.0 and points[0].false_positive_rate == 1.0
    assert points[1].true_positives == 0 and points[1].false_positives == 0
    assert points[1].true_negatives == 3 and points[1].false_negatives == 3


def test_sweep_uses_confidence_not_the_shipped_flag():
    # The shipped flag says no, the score says 0.9: at 0.5 the sweep
    # must count this fraud case as caught.
    cases = [_case("f1", True, 0.9, flagged=False)]
    (point,) = sweep_thresholds(cases, thresholds=[0.5])
    assert point.true_positives == 1


def test_default_thresholds_are_the_observed_scores_plus_endpoints():
    assert default_thresholds(CASES) == [0.0, 0.1, 0.2, 0.3, 0.6, 0.7, 0.9, 1.0]
    points = sweep_thresholds(CASES)
    assert [p.threshold for p in points] == default_thresholds(CASES)


def test_thresholds_are_sorted_and_deduplicated():
    points = sweep_thresholds(CASES, thresholds=[0.8, 0.2, 0.8, 0.5])
    assert [p.threshold for p in points] == [0.2, 0.5, 0.8]


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5", None])
def test_sweep_rejects_bad_thresholds(bad):
    with pytest.raises(ValueError, match="threshold"):
        sweep_thresholds(CASES, thresholds=[bad])


def test_sweep_rejects_an_empty_threshold_list():
    with pytest.raises(ValueError, match="empty"):
        sweep_thresholds(CASES, thresholds=[])


def test_best_threshold_by_f1():
    best = best_threshold(sweep_thresholds(CASES), criterion="f1")
    # 0.3 catches all three fraud cases and one benign case.
    assert best.threshold == 0.3
    assert best.f1_score == pytest.approx(6 / 7)


def test_best_threshold_by_youden_can_differ_from_f1():
    best = best_threshold(sweep_thresholds(CASES), criterion="youden")
    assert best.youden_j == pytest.approx(2 / 3)
    assert best.threshold in (0.3, 0.6, 0.9)


def test_best_threshold_ties_go_to_the_lowest_threshold():
    # Scores where several cut points give the same F1.
    cases = [_case("f1", True, 0.9), _case("b1", False, 0.1)]
    best = best_threshold(sweep_thresholds(cases, thresholds=[0.2, 0.5, 0.9]))
    assert best.threshold == 0.2


def test_best_threshold_rejects_empty_points_and_bad_criterion():
    with pytest.raises(ValueError, match="empty"):
        best_threshold([])
    with pytest.raises(ValueError, match="criterion"):
        best_threshold(sweep_thresholds(CASES), criterion="accuracy")


class ScoredDetector:
    """Flags at 0.5, but its scores carry more information than that."""

    SCORES = {"ato-001": 0.95, "ato-002": 0.85, "ato-003": 0.4, "ato-004": 0.45}

    def decide(self, case):
        score = self.SCORES[case.id]
        return DetectorResult(flagged=score >= 0.5, confidence=score)


def test_evaluator_results_sweep_and_best_threshold():
    results = Evaluator(ScoredDetector()).run(AttackPack.load("account_takeover"))
    points = results.threshold_sweep(thresholds=[0.5, 0.9])
    assert points[0].true_positives == 2 and points[0].false_positives == 0
    assert points[1].true_positives == 1 and points[1].false_negatives == 2
    best = results.best_threshold()
    assert best.f1_score >= points[0].f1_score


def test_empty_results_sweep_to_zero_counts():
    points = sweep_thresholds([], thresholds=[0.5])
    assert points[0].n_cases == 0
    assert points[0].detection_rate == 0.0
    assert points[0].f1_score == 0.0


def _metrics(**overrides):
    values = dict(
        pack_name="t", n_cases=10, n_fraud=5, n_benign=5,
        true_positives=4, false_positives=1, true_negatives=4,
        false_negatives=1, avg_latency_ms=0.0, avg_confidence_on_hits=0.0,
    )
    values.update(overrides)
    return PackMetrics(**values)


def test_pack_metrics_f1_specificity_balanced_accuracy():
    m = _metrics()
    assert m.f1_score == pytest.approx(0.8)
    assert m.specificity == pytest.approx(0.8)
    assert m.balanced_accuracy == pytest.approx(0.8)
    assert m.accuracy == pytest.approx(0.8)


def test_pack_metrics_flag_everything_scores_half_on_balanced_accuracy():
    m = _metrics(true_positives=5, false_positives=5, true_negatives=0, false_negatives=0)
    assert m.detection_rate == 1.0
    assert m.specificity == 0.0
    assert m.balanced_accuracy == 0.5


def test_pack_metrics_new_scores_are_zero_on_an_empty_pack():
    m = _metrics(n_cases=0, n_fraud=0, n_benign=0, true_positives=0,
                 false_positives=0, true_negatives=0, false_negatives=0)
    assert m.f1_score == 0.0
    assert m.specificity == 0.0
    assert m.balanced_accuracy == 0.0
    assert m.accuracy == 0.0
