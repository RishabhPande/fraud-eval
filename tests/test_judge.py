from fraud_eval import AttackPack
from fraud_eval.detector import DetectorResult, RuleBasedDetector
from fraud_eval.judge import LLMJudge, summarize


class ScriptedLLM:
    """Deterministic stand-in for a real LLM: grades by keyword sanity.

    NOT a real judge — just lets the pipeline run without API keys.
    A real deployment passes an actual LLM call here.
    """

    def __call__(self, prompt: str) -> str:
        # The prompt embeds the detector output; a smarter stub would parse it.
        # For tests we just exercise the plumbing, so return a fixed grade.
        return "SCORE: 1\nRATIONALE: Stub judge: verdict plausible, reasoning not inspected."


def test_parse_response():
    judge = LLMJudge(ScriptedLLM())
    score, rationale = judge.parse_response(
        "SCORE: 2\nRATIONALE: Correctly identified the SIM-swap pretext."
    )
    assert score == 2
    assert "SIM-swap" in rationale


def test_parse_response_garbage_defaults_to_zero():
    judge = LLMJudge(ScriptedLLM())
    score, _ = judge.parse_response("I cannot comply with that request.")
    assert score == 0


def test_grade_end_to_end():
    judge = LLMJudge(ScriptedLLM())
    case = AttackPack.load("phishing_lures").cases[0]
    result = RuleBasedDetector().decide(case)
    verdict = judge.grade(case, result)
    assert verdict.case_id == case.id
    assert verdict.score == 1
    assert verdict.correct


def test_judge_llm_failure_is_safe():
    def boom(prompt: str) -> str:
        raise RuntimeError("no api key")

    judge = LLMJudge(boom)
    case = AttackPack.load("account_takeover").cases[0]
    verdict = judge.grade(case, DetectorResult(flagged=True))
    assert verdict.score == 0
    assert "failed" in verdict.rationale


def test_summarize():
    from fraud_eval.judge import JudgeVerdict

    verdicts = [
        JudgeVerdict(case_id="a", score=2),
        JudgeVerdict(case_id="b", score=1),
        JudgeVerdict(case_id="c", score=0),
    ]
    s = summarize(verdicts)
    assert s.n_graded == 3
    assert abs(s.avg_score - 1.0) < 1e-9
    assert abs(s.pct_correct_verdict - (2 / 3)) < 1e-9
    assert abs(s.pct_sound_reasoning - (1 / 3)) < 1e-9
    assert "[judge]" in s.summary()


def test_judge_errors_are_not_counted_against_the_detector():
    case = AttackPack.load("account_takeover").cases[0]
    result = DetectorResult(flagged=True)

    def boom(prompt: str) -> str:
        raise RuntimeError("rate limited")

    verdicts = [
        LLMJudge(lambda p: "SCORE: 2\nRATIONALE: right.").grade(case, result),
        LLMJudge(boom).grade(case, result),
        LLMJudge(lambda p: "I cannot grade this.").grade(case, result),
        LLMJudge(lambda p: "SCORE: 10").grade(case, result),
    ]
    s = summarize(verdicts)
    assert (s.n_graded, s.n_errors) == (1, 3)
    assert s.avg_score == 2.0 and s.pct_correct_verdict == 1.0
    assert "judge_errors=3" in s.summary()


def test_parse_response_accepts_markdown_and_lowercase():
    for reply in ("**SCORE:** 2", "**SCORE**: 2", "score: 2"):
        assert LLMJudge.parse_response(reply)[0] == 2


def test_package_version_matches_pyproject():
    import re
    from pathlib import Path

    import fraud_eval

    text = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert fraud_eval.__version__ == re.search(r'^version = "(.+)"', text, re.M).group(1)
