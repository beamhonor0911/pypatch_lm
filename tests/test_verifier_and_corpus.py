"""Tests for the synthetic bug-repair corpus and isolated execution verifier."""

from pypatch_lm.corpus import build_synthetic_corpus
from pypatch_lm.settings import RepairSpec
from pypatch_lm.verifier import run_iterative_repair, verify_candidate


def test_all_corpus_samples_fail_buggy_and_pass_fixed() -> None:
    samples = build_synthetic_corpus()
    assert len(samples) >= 20

    for sample in samples:
        buggy_outcome = verify_candidate(sample.buggy_code, sample.tests, timeout_seconds=3.0)
        assert not buggy_outcome.passed, f"Expected buggy code to fail for {sample.sample_id}"

        fixed_outcome = verify_candidate(sample.fixed_code, sample.tests, timeout_seconds=3.0)
        assert fixed_outcome.passed, (
            f"Expected fixed code to pass for {sample.sample_id}: {fixed_outcome.error_summary}"
        )


def test_syntax_error_is_rejected_without_execution() -> None:
    outcome = verify_candidate("def broken(:\n    pass", "assert True")
    assert not outcome.syntax_ok
    assert not outcome.exec_ok
    assert not outcome.passed
    assert "SyntaxError" in outcome.error_summary


def test_timeout_protection() -> None:
    infinite = "while True:\n    pass"
    outcome = verify_candidate(infinite, "", timeout_seconds=0.4)
    assert outcome.syntax_ok
    assert not outcome.exec_ok
    assert "TimeoutError" in outcome.error_summary


def test_iterative_repair_uses_feedback_to_converge() -> None:
    buggy = "def inc(x):\n    return x"
    tests = "assert inc(2) == 3"

    def mock_generator(_code: str, error_msg: str, iteration: int) -> str:
        if iteration == 1:
            return "def inc(x):\n    return x - 1"
        assert "AssertionError" in error_msg
        return "def inc(x):\n    return x + 1"

    result = run_iterative_repair(
        buggy_code=buggy,
        tests=tests,
        repair_spec=RepairSpec(max_iterations=3, timeout_seconds=2.0),
        candidate_fn=mock_generator,
    )
    assert result.succeeded
    assert len(result.attempts) == 2
    assert "return x + 1" in result.final_code
    assert "--- buggy.py" in result.diff_text
