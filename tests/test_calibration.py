import pytest

from fraud_eval import AttackPack, Evaluator
from fraud_eval.calibration import (
    brier_score,
    calibration_report,
    expected_calibration_error,
    reliability_bins,
)
from fraud_eval.detector import DetectorResult
from fraud_eval.runner import CaseResult


def _case(case_id, label, confidence):
    flagged = isinstance(confidence, float) and confidence >= 0.5
    return CaseResult(
        case_id=case_id,
        label=label,
        result=DetectorResult(flagged=flagged, confidence=confidence),
    )


# Four fraud cases scored 0.9, 0.8, 0.2, 0.1 and four benign scored
# 0.9, 0.4, 0.2, 0.0, chosen so bin maths can be checked by hand.
CASES = [
    _case("f1", True, 0.9),
    _case("f2", True, 0.8),
    _case("f3", True, 0.2),
    _case("f4", True, 0.1),
    _case("b1", False, 0.9),
    _case("b2", False, 0.4),
    _case("b3", False, 0.2),
    _case("b4", False, 0.0),
]


def test_bins_group_cases_and_compare_prediction_to_rate():
    bins = reliability_bins(CASES, n_bins=2)
    assert len(bins) == 2
    low, high = bins
    # Low bin: confidences 0.2, 0.1, 0.4, 0.2, 0.0 - two fraud, three benign.
    assert low.n_cases == 5
    assert low.avg_confidence == pytest.approx(0.18)
    assert low.fraud_rate == pytest.approx(0.4)
    # High bin: 0.9, 0.8, 0.9 - two fraud, one benign.
    assert high.n_cases == 3
    assert high.avg_confidence == pytest.approx(2.6 / 3)
    assert high.fraud_rate == pytest.approx(2 / 3)
    assert high.gap == pytest.approx(abs(2.6 / 3 - 2 / 3))


def test_confidence_of_one_lands_in_the_last_bin():
    bins = reliability_bins([_case("f1", True, 1.0)], n_bins=10)
    assert bins[-1].n_cases == 1
    assert sum(b.n_cases for b in bins) == 1


def test_empty_bins_are_kept_with_zero_gap():
    bins = reliability_bins([_case("f1", True, 0.05)], n_bins=4)
    assert len(bins) == 4
    assert bins[0].n_cases == 1
    assert all(b.n_cases == 0 and b.gap == 0.0 for b in bins[1:])


def test_perfect_calibration_has_zero_ece_in_a_single_bin():
    # Two fraud and two benign, all scored 0.5: prediction equals rate.
    cases = [
        _case("f1", True, 0.5), _case("f2", True, 0.5),
        _case("b1", False, 0.5), _case("b2", False, 0.5),
    ]
    assert expected_calibration_error(cases, n_bins=1) == pytest.approx(0.0)


def test_ece_is_the_case_weighted_bin_gap():
    report = calibration_report(CASES, n_bins=2)
    low_gap = abs(0.18 - 0.4)
    high_gap = abs(2.6 / 3 - 2 / 3)
    assert report.expected_calibration_error == pytest.approx(
        (5 * low_gap + 3 * high_gap) / 8
    )
    assert report.maximum_calibration_error == pytest.approx(low_gap)
    assert report.n_cases == 8


def test_brier_score_matches_hand_computed_value():
    expected = (
        0.01 + 0.04 + 0.64 + 0.81 + 0.81 + 0.16 + 0.04 + 0.0
    ) / 8
    assert brier_score(CASES) == pytest.approx(expected)


def test_brier_score_is_zero_for_perfect_confident_predictions():
    cases = [_case("f1", True, 1.0), _case("b1", False, 0.0)]
    assert brier_score(cases) == pytest.approx(0.0)
    assert calibration_report(cases).expected_calibration_error == pytest.approx(0.0)


def test_brier_score_is_one_for_perfectly_wrong_confident_predictions():
    cases = [_case("f1", True, 0.0), _case("b1", False, 1.0)]
    assert brier_score(cases) == pytest.approx(1.0)


def test_empty_run_reports_zero_scores_and_empty_bins():
    report = calibration_report([], n_bins=3)
    assert report.n_cases == 0
    assert report.expected_calibration_error == 0.0
    assert report.maximum_calibration_error == 0.0
    assert report.brier_score == 0.0
    assert len(report.bins) == 3
    assert "cases=0" in report.summary()


def test_report_summary_lists_nonempty_bins():
    report = calibration_report(CASES, n_bins=2)
    text = report.summary()
    assert "ece=" in text and "brier=" in text
    assert text.count("cases=") == 3  # header plus two nonempty bins


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5", None])
def test_calibration_rejects_bad_confidences(bad):
    with pytest.raises(ValueError, match="confidence"):
        calibration_report([_case("x", True, bad)])


@pytest.mark.parametrize("bad_bins", [0, -1, 101, 2.5, True, "10"])
def test_calibration_rejects_bad_bin_counts(bad_bins):
    with pytest.raises(ValueError, match="n_bins"):
        calibration_report(CASES, n_bins=bad_bins)


class ScoredDetector:
    SCORES = {"ato-001": 0.9, "ato-002": 0.8, "ato-003": 0.7, "ato-004": 0.1}

    def decide(self, case):
        score = self.SCORES[case.id]
        return DetectorResult(flagged=score >= 0.5, confidence=score)


def test_evaluator_results_calibration():
    results = Evaluator(ScoredDetector()).run(AttackPack.load("account_takeover"))
    report = results.calibration(n_bins=2)
    assert report.n_cases == 4
    # Brier is independent of binning and checkable from the scores:
    # fraud cases score 0.9, 0.8, 0.7 and the benign case scores 0.1.
    assert report.brier_score == pytest.approx((0.01 + 0.04 + 0.09 + 0.01) / 4)
