import pytest

from fraud_eval import (
    AttackPack,
    Evaluator,
    Leaderboard,
    LeaderboardEntry,
    rank_entries,
)
from fraud_eval.detector import RuleBasedDetector
from fraud_eval.metrics import PackMetrics
from fraud_eval.runner import EvaluationResults


def _metrics(pack_name, **overrides):
    values = dict(
        pack_name=pack_name, n_cases=10, n_fraud=5, n_benign=5,
        true_positives=4, false_positives=1, true_negatives=4,
        false_negatives=1, avg_latency_ms=10.0, avg_confidence_on_hits=0.9,
        total_cost_usd=0.0, n_errors=0,
    )
    values.update(overrides)
    return PackMetrics(**values)


def _results(*packs):
    return EvaluationResults(pack_metrics=list(packs))


def _entry(name, **overrides):
    values = dict(
        name=name, n_packs=5, n_cases=20, detection_rate=0.5,
        false_positive_rate=0.1, precision=0.8, f1_score=0.6,
        balanced_accuracy=0.7, accuracy=0.75, error_rate=0.0,
        cost_per_correct_decision=0.0, total_cost_usd=0.0,
        avg_latency_ms=1.0,
    )
    values.update(overrides)
    return LeaderboardEntry(**values)


def test_from_results_averages_rates_over_packs():
    results = _results(
        _metrics("a"),
        _metrics("b", true_positives=2, false_positives=0, true_negatives=5,
                 false_negatives=3, avg_latency_ms=30.0, total_cost_usd=0.08,
                 n_errors=1),
    )
    entry = LeaderboardEntry.from_results("det", results)
    assert entry.n_packs == 2 and entry.n_cases == 20
    # Pack a: detection 0.8, FPR 0.2. Pack b: detection 0.4, FPR 0.0.
    assert entry.detection_rate == pytest.approx(0.6)
    assert entry.false_positive_rate == pytest.approx(0.1)
    assert entry.precision == pytest.approx((0.8 + 1.0) / 2)
    assert entry.accuracy == pytest.approx((0.8 + 0.7) / 2)
    # Errors and cost pool across packs; latency is case-weighted.
    assert entry.error_rate == pytest.approx(1 / 20)
    assert entry.total_cost_usd == pytest.approx(0.08)
    assert entry.cost_per_correct_decision == pytest.approx(0.08 / 15)
    assert entry.avg_latency_ms == pytest.approx(20.0)
    assert "[det]" in entry.summary()


def test_from_results_rejects_bad_names_and_empty_results():
    with pytest.raises(ValueError, match="name"):
        LeaderboardEntry.from_results("", _results(_metrics("a")))
    with pytest.raises(ValueError, match="name"):
        LeaderboardEntry.from_results(None, _results(_metrics("a")))
    with pytest.raises(ValueError, match="at least one"):
        LeaderboardEntry.from_results("det", _results())


def test_rank_entries_orders_by_balanced_accuracy_by_default():
    weak = _entry("weak", balanced_accuracy=0.5)
    strong = _entry("strong", balanced_accuracy=0.9)
    mid = _entry("mid", balanced_accuracy=0.7)
    ranked = rank_entries([weak, strong, mid])
    assert [e.name for e in ranked] == ["strong", "mid", "weak"]


def test_flag_everything_loses_on_balanced_accuracy_wins_on_detection():
    flag_all = _entry("flag-all", detection_rate=1.0, false_positive_rate=1.0,
                      precision=0.65, f1_score=0.79, balanced_accuracy=0.5,
                      accuracy=0.65)
    honest = _entry("honest", detection_rate=0.6, false_positive_rate=0.0,
                    balanced_accuracy=0.8)
    assert rank_entries([flag_all, honest])[0].name == "honest"
    by_detection = rank_entries([flag_all, honest], criterion="detection")
    assert by_detection[0].name == "flag-all"


def test_rank_entries_ties_break_on_fpr_then_name():
    high_fpr = _entry("aaa", balanced_accuracy=0.7, false_positive_rate=0.3)
    low_fpr = _entry("zzz", balanced_accuracy=0.7, false_positive_rate=0.1)
    assert rank_entries([high_fpr, low_fpr])[0].name == "zzz"
    same = _entry("mmm", balanced_accuracy=0.7, false_positive_rate=0.1)
    assert rank_entries([same, low_fpr])[0].name == "mmm"


def test_rank_entries_rejects_a_bad_criterion_and_ranks_nothing():
    with pytest.raises(ValueError, match="criterion"):
        rank_entries([_entry("x")], criterion="accuracy")
    assert rank_entries([]) == []


def test_submit_replaces_an_entry_with_the_same_name():
    board = Leaderboard()
    board.submit("det", _results(_metrics("a")))
    board.submit("det", _results(_metrics("a", true_positives=5,
                                          false_negatives=0)))
    assert len(board) == 1
    assert board.best().detection_rate == pytest.approx(1.0)


def test_empty_board_has_no_best_and_a_header_only_table():
    board = Leaderboard()
    assert board.best() is None
    assert board.entries() == []
    lines = board.to_markdown().splitlines()
    assert len(lines) == 2 and "Detector" in lines[0]


def test_markdown_lists_entries_in_rank_order():
    board = Leaderboard([_entry("weak", balanced_accuracy=0.5),
                         _entry("strong", balanced_accuracy=0.9)])
    table = board.to_markdown()
    assert table.index("strong") < table.index("weak")
    assert "| 1 | strong | 20 |" in table


def test_board_survives_a_json_round_trip(tmp_path):
    board = Leaderboard()
    board.submit("det", _results(_metrics("a"), _metrics("b", n_errors=2)))
    board.submit("other", _results(_metrics("a")))
    path = tmp_path / "board.json"
    board.save(path)
    loaded = Leaderboard.load(path)
    assert loaded.entries() == board.entries()
    assert loaded.to_markdown() == board.to_markdown()


def test_entry_dict_round_trip():
    entry = _entry("det", total_cost_usd=1.25, cost_per_correct_decision=0.05)
    assert LeaderboardEntry.from_dict(entry.to_dict()) == entry


def test_evaluator_run_submits_with_the_readme_baseline_numbers():
    packs = [AttackPack.load(name) for name in AttackPack.available()]
    results = Evaluator(RuleBasedDetector()).run(packs)
    board = Leaderboard()
    entry = board.submit("rule-based baseline", results)
    assert entry.n_cases == 20 and entry.n_packs == 5
    # The README attack-pack table: pack-average detection 0.05, FPR 0.00.
    assert entry.detection_rate == pytest.approx(0.05)
    assert entry.false_positive_rate == pytest.approx(0.0)
    assert entry.error_rate == 0.0
