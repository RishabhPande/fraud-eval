import pytest

from fraud_eval import AttackPack, Evaluator, compare_runs, mcnemar_exact_p_value
from fraud_eval.detector import DetectorResult, RuleBasedDetector
from fraud_eval.metrics import PackMetrics
from fraud_eval.runner import CaseResult, EvaluationResults


def _case(case_id, label, flagged):
    return CaseResult(
        case_id=case_id,
        label=label,
        result=DetectorResult(flagged=flagged, confidence=0.9 if flagged else 0.1),
    )


def _metrics(pack_name, **overrides):
    values = dict(
        pack_name=pack_name, n_cases=4, n_fraud=2, n_benign=2,
        true_positives=1, false_positives=0, true_negatives=2,
        false_negatives=1, avg_latency_ms=5.0, avg_confidence_on_hits=0.9,
        total_cost_usd=0.0, n_errors=0,
    )
    values.update(overrides)
    return PackMetrics(**values)


def _results(cases, packs=()):
    return EvaluationResults(pack_metrics=list(packs), case_results=list(cases))


def test_compare_counts_discordant_cases_and_names_them():
    baseline = _results([
        _case("a", True, True),    # both right
        _case("b", True, False),   # challenger gains this one
        _case("c", False, False),  # challenger loses this one
        _case("d", True, False),   # both wrong
    ])
    challenger = _results([
        _case("a", True, True),
        _case("b", True, True),
        _case("c", False, True),
        _case("d", True, False),
    ])
    report = compare_runs(baseline, challenger)
    assert report.n_cases == 4
    assert report.both_correct == 1 and report.both_wrong == 1
    assert report.baseline_only_correct == 1
    assert report.challenger_only_correct == 1
    assert report.gained_case_ids == ["b"]
    assert report.lost_case_ids == ["c"]
    assert report.net_correct_change == 0
    assert report.accuracy_delta == pytest.approx(0.0)
    # One discordant case each way is a coin flip: no evidence at all.
    assert report.mcnemar_p_value == pytest.approx(1.0)
    assert "mcnemar_p=1.000" in report.summary()


def test_compare_net_gain_and_accuracy_delta():
    baseline = _results([_case("a", True, False), _case("b", False, True)])
    challenger = _results([_case("a", True, True), _case("b", False, False)])
    report = compare_runs(baseline, challenger)
    assert report.baseline_correct == 0 and report.challenger_correct == 2
    assert report.net_correct_change == 2
    assert report.baseline_accuracy == pytest.approx(0.0)
    assert report.challenger_accuracy == pytest.approx(1.0)
    assert report.accuracy_delta == pytest.approx(1.0)
    assert report.gained_case_ids == ["a", "b"]
    assert report.lost_case_ids == []


def test_mcnemar_exact_values():
    assert mcnemar_exact_p_value(0, 0) == pytest.approx(1.0)
    # 9 discordant cases all one way: 2 * (1/2)^9.
    assert mcnemar_exact_p_value(0, 9) == pytest.approx(2 * 0.5 ** 9)
    # 8 one way, 1 the other: 2 * (C(9,0) + C(9,1)) / 2^9 = 20/512.
    assert mcnemar_exact_p_value(8, 1) == pytest.approx(20 / 512)
    assert mcnemar_exact_p_value(1, 8) == pytest.approx(20 / 512)
    # A perfectly split discordance can never beat 1.0 after doubling.
    assert mcnemar_exact_p_value(5, 5) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="negative"):
        mcnemar_exact_p_value(-1, 2)


def test_compare_rejects_mismatched_runs():
    one = _results([_case("a", True, True)])
    other_id = _results([_case("b", True, True)])
    with pytest.raises(ValueError, match="same case ids"):
        compare_runs(one, other_id)
    relabelled = _results([_case("a", False, True)])
    with pytest.raises(ValueError, match="different labels"):
        compare_runs(one, relabelled)
    duplicated = _results([_case("a", True, True), _case("a", True, False)])
    with pytest.raises(ValueError, match="duplicate"):
        compare_runs(duplicated, duplicated)
    with pytest.raises(ValueError, match="case results"):
        compare_runs(_results([]), _results([]))


def test_compare_pack_deltas_only_for_shared_packs():
    baseline = _results(
        [_case("a", True, True)],
        packs=[_metrics("shared"), _metrics("baseline_only_pack")],
    )
    challenger = _results(
        [_case("a", True, True)],
        packs=[
            _metrics(
                "shared", true_positives=2, false_negatives=0,
                false_positives=1, true_negatives=1, total_cost_usd=0.03,
            ),
            _metrics("challenger_only_pack"),
        ],
    )
    report = compare_runs(baseline, challenger)
    assert [d.pack_name for d in report.pack_deltas] == ["shared"]
    delta = report.pack_deltas[0]
    # Baseline detection 0.5, FPR 0.0; challenger detection 1.0, FPR 0.5.
    assert delta.detection_rate == pytest.approx(0.5)
    assert delta.false_positive_rate == pytest.approx(0.5)
    assert delta.total_cost_usd == pytest.approx(0.03)
    assert delta.summary().startswith("[shared]")
    as_dict = report.to_dict()
    assert as_dict["pack_deltas"][0]["pack_name"] == "shared"
    assert as_dict["gained_case_ids"] == []


def test_compare_real_runs_and_convenience_method():
    class FlagEverything:
        def decide(self, case):
            return DetectorResult(flagged=True, confidence=1.0, label="flag-all")

    packs = [AttackPack.load(name) for name in AttackPack.available()]
    baseline = Evaluator(RuleBasedDetector()).run(packs)
    challenger = Evaluator(FlagEverything()).run(packs)
    report = baseline.compare_to(challenger)
    assert report.n_cases == 20
    # Flag everything is right on all 13 fraud cases and wrong on all
    # 7 benign ones, so its correct count is fixed at 13.
    assert report.challenger_correct == 13
    # The gains are the fraud cases the baseline missed. The losses
    # are the benign cases the baseline correctly left alone and the
    # challenger flags anyway.
    assert report.gained_case_ids and report.lost_case_ids
    assert len(report.lost_case_ids) == 7
    assert report.net_correct_change == 13 - report.baseline_correct
    assert len(report.pack_deltas) == len(packs)
    # Same comparison through the module-level function agrees.
    assert compare_runs(baseline, challenger).to_dict() == report.to_dict()
