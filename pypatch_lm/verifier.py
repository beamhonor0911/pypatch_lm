"""Isolated subprocess Python code verifier and iterative feedback repair loop."""

from __future__ import annotations

import difflib
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from pypatch_lm.corpus import extract_patch_code, extract_target_after_sep, format_prompt
from pypatch_lm.py_tokenizer import PythonLexemeTokenizer
from pypatch_lm.settings import RepairSpec
from pypatch_lm.transformer import PyPatchTransformer


@dataclass
class VerificationOutcome:
    """Result of syntax checking, executing, and testing candidate Python code."""

    syntax_ok: bool
    exec_ok: bool
    tests_ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    error_summary: str = ""

    @property
    def passed(self) -> bool:
        """Return True when syntax, execution, and unit tests all succeed."""
        return self.syntax_ok and self.exec_ok and self.tests_ok


@dataclass
class RepairAttempt:
    """Record of one candidate generation and its verification outcome."""

    iteration: int
    candidate_code: str
    outcome: VerificationOutcome


@dataclass
class RepairSessionResult:
    """Complete trace across iterative repair attempts."""

    final_code: str
    succeeded: bool
    attempts: list[RepairAttempt] = field(default_factory=list)
    diff_text: str = ""


def check_syntax(code: str) -> tuple[bool, str]:
    """Validate Python syntax using the built-in compiler without executing."""
    if not code.strip():
        return False, "SyntaxError: empty candidate code"
    try:
        compile(code, "<candidate>", "exec")
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"


def verify_candidate(
    candidate_code: str,
    unit_tests: str = "",
    timeout_seconds: float = 3.0,
) -> VerificationOutcome:
    """Compile and run candidate code + optional unit tests in an isolated temp dir."""
    syntax_ok, syntax_err = check_syntax(candidate_code)
    if not syntax_ok:
        return VerificationOutcome(
            syntax_ok=False,
            exec_ok=False,
            tests_ok=False,
            returncode=-1,
            stderr=syntax_err,
            error_summary=syntax_err,
        )

    if unit_tests.strip():
        tests_syntax_ok, tests_err = check_syntax(unit_tests)
        if not tests_syntax_ok:
            return VerificationOutcome(
                syntax_ok=True,
                exec_ok=False,
                tests_ok=False,
                returncode=-1,
                stderr=tests_err,
                error_summary=f"Invalid unit test syntax: {tests_err}",
            )

    with tempfile.TemporaryDirectory(prefix="pypatch_verify_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        solution_file = tmp_path / "candidate.py"
        solution_file.write_text(candidate_code.rstrip() + "\n", encoding="utf-8")

        exec_proc = _run_python_file(solution_file, tmp_path, timeout_seconds)
        if exec_proc.returncode != 0:
            summary = _summarize_stderr(exec_proc.stderr, fallback="Runtime error")
            return VerificationOutcome(
                syntax_ok=True,
                exec_ok=False,
                tests_ok=False,
                returncode=exec_proc.returncode,
                stdout=exec_proc.stdout,
                stderr=exec_proc.stderr,
                error_summary=summary,
            )

        if not unit_tests.strip():
            return VerificationOutcome(
                syntax_ok=True,
                exec_ok=True,
                tests_ok=True,
                returncode=0,
                stdout=exec_proc.stdout,
                stderr=exec_proc.stderr,
            )

        harness_file = tmp_path / "run_tests.py"
        harness_source = (
            candidate_code.rstrip()
            + "\n\n# --- Unit Tests ---\n"
            + unit_tests.strip()
            + "\n"
        )
        harness_file.write_text(harness_source, encoding="utf-8")

        test_proc = _run_python_file(harness_file, tmp_path, timeout_seconds)
        tests_ok = test_proc.returncode == 0
        summary = "" if tests_ok else _summarize_stderr(test_proc.stderr, fallback="Unit tests failed")
        return VerificationOutcome(
            syntax_ok=True,
            exec_ok=True,
            tests_ok=tests_ok,
            returncode=test_proc.returncode,
            stdout=test_proc.stdout,
            stderr=test_proc.stderr,
            error_summary=summary,
        )


def _run_python_file(
    script_path: Path,
    cwd: Path,
    timeout_seconds: float,
) -> subprocess.CompletedProcess[str]:
    """Execute a Python file in an isolated subprocess with timeout protection."""
    try:
        return subprocess.run(
            [sys.executable, "-I", str(script_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            args=[sys.executable, str(script_path)],
            returncode=124,
            stdout="",
            stderr=f"TimeoutError: execution exceeded {timeout_seconds:.1f}s",
        )


def _summarize_stderr(stderr: str, fallback: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else fallback


def compute_unified_diff(original: str, repaired: str) -> str:
    """Return a readable unified diff between buggy and candidate code."""
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        repaired.splitlines(keepends=True),
        fromfile="buggy.py",
        tofile="patched.py",
    )
    return "".join(diff)


def generate_candidate_from_model(
    model: PyPatchTransformer,
    tokenizer: PythonLexemeTokenizer,
    buggy_code: str,
    description: str,
    error_trace: str,
    tests: str,
    repair_spec: RepairSpec,
    device: str = "cpu",
) -> str:
    """Encode a repair prompt, sample from the model, and decode the patch."""
    prompt_text = format_prompt(
        buggy_code=buggy_code,
        description=description,
        error_trace=error_trace,
        tests=tests,
    )
    prompt_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
    prompt_ids.append(tokenizer.sep_id)

    max_prompt_len = max(1, model.spec.context_length - 1)
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    tensor_in = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = model.generate(
        tensor_in,
        max_new_tokens=repair_spec.max_new_tokens,
        temperature=repair_spec.temperature,
        top_k=repair_spec.top_k,
        eos_id=tokenizer.eos_id,
    )[0].tolist()

    generated_tail = out_ids[len(prompt_ids) :]
    decoded = extract_target_after_sep(generated_tail, tokenizer)
    return extract_patch_code(decoded)


def run_iterative_repair(
    buggy_code: str,
    description: str = "",
    error_trace: str = "",
    tests: str = "",
    repair_spec: RepairSpec | None = None,
    candidate_fn: Callable[[str, str, int], str] | None = None,
    model: PyPatchTransformer | None = None,
    tokenizer: PythonLexemeTokenizer | None = None,
    device: str = "cpu",
) -> RepairSessionResult:
    """Run iterative generation + execution-verified feedback repair."""
    spec = repair_spec or RepairSpec()
    if candidate_fn is None:
        if model is None or tokenizer is None:
            raise ValueError("Provide either candidate_fn or both model and tokenizer.")

        def _default_candidate(code: str, err: str, _iter: int) -> str:
            return generate_candidate_from_model(
                model=model,
                tokenizer=tokenizer,
                buggy_code=code,
                description=description,
                error_trace=err,
                tests=tests,
                repair_spec=spec,
                device=device,
            )

        candidate_fn = _default_candidate

    attempts: list[RepairAttempt] = []
    current_code = buggy_code
    current_error = error_trace
    last_candidate = buggy_code

    for iteration in range(1, spec.max_iterations + 1):
        candidate = candidate_fn(current_code, current_error, iteration)
        outcome = verify_candidate(
            candidate_code=candidate,
            unit_tests=tests,
            timeout_seconds=spec.timeout_seconds,
        )
        attempts.append(RepairAttempt(iteration=iteration, candidate_code=candidate, outcome=outcome))
        last_candidate = candidate

        if outcome.passed:
            return RepairSessionResult(
                final_code=candidate,
                succeeded=True,
                attempts=attempts,
                diff_text=compute_unified_diff(buggy_code, candidate),
            )

        current_code = candidate if candidate.strip() else buggy_code
        current_error = outcome.error_summary or current_error

    return RepairSessionResult(
        final_code=last_candidate,
        succeeded=False,
        attempts=attempts,
        diff_text=compute_unified_diff(buggy_code, last_candidate),
    )
