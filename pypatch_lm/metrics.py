"""Multi-tier evaluation suite covering LM, textual, and execution metrics."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader

from pypatch_lm.corpus import BugSample, RepairSequenceDataset
from pypatch_lm.engine import evaluate_loss
from pypatch_lm.py_tokenizer import PythonLexemeTokenizer
from pypatch_lm.settings import RepairSpec
from pypatch_lm.transformer import PyPatchTransformer
from pypatch_lm.verifier import run_iterative_repair


@dataclass
class EvaluationReport:
    """Aggregate metrics across language modeling and functional code repair."""

    examples_evaluated: int
    val_loss: float
    perplexity: float
    token_accuracy: float
    exact_match_rate: float
    mean_edit_distance: float
    syntax_valid_rate: float
    execution_pass_rate: float
    unit_test_pass_rate: float
    repair_success_rate: float


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance using O(min(m, n)) space."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@torch.no_grad()
def compute_token_accuracy(
    model: PyPatchTransformer,
    loader: DataLoader,
    pad_id: int,
    device: str,
) -> float:
    """Compute next-token prediction accuracy ignoring padding tokens."""
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits, _ = model(inputs)
        preds = torch.argmax(logits, dim=-1)
        mask = targets != pad_id
        correct += int(((preds == targets) & mask).sum().item())
        total += int(mask.sum().item())
    return float(correct) / float(total) if total > 0 else 0.0


def evaluate_model(
    model: PyPatchTransformer,
    tokenizer: PythonLexemeTokenizer,
    samples: Sequence[BugSample],
    repair_spec: RepairSpec,
    device: str = "cpu",
    report_path: str | Path | None = None,
) -> EvaluationReport:
    """Evaluate LM quality and execution-based repair rates on validation samples."""
    dataset = RepairSequenceDataset(samples, tokenizer, model.spec.context_length)
    loader = DataLoader(dataset, batch_size=min(4, max(1, len(dataset))), shuffle=False)

    val_loss = evaluate_loss(model, loader, pad_id=tokenizer.pad_id, device=device)
    ppl = math.exp(min(val_loss, 20.0))
    tok_acc = compute_token_accuracy(model, loader, pad_id=tokenizer.pad_id, device=device)

    exact_matches = 0
    edit_distances: list[int] = []
    syntax_hits = 0
    exec_hits = 0
    test_hits = 0
    repair_hits = 0

    for sample in samples:
        session = run_iterative_repair(
            buggy_code=sample.buggy_code,
            description=sample.description,
            error_trace=sample.error_trace,
            tests=sample.tests,
            repair_spec=repair_spec,
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        candidate = session.final_code
        if candidate.strip() == sample.fixed_code.strip():
            exact_matches += 1
        edit_distances.append(levenshtein_distance(candidate.strip(), sample.fixed_code.strip()))

        last_outcome = session.attempts[-1].outcome if session.attempts else None
        if session.succeeded:
            syntax_hits += 1
            exec_hits += 1
            test_hits += 1
            repair_hits += 1
        elif last_outcome is not None:
            syntax_hits += int(last_outcome.syntax_ok)
            exec_hits += int(last_outcome.exec_ok)
            test_hits += int(last_outcome.tests_ok)

    n = max(1, len(samples))
    report = EvaluationReport(
        examples_evaluated=len(samples),
        val_loss=round(val_loss, 4),
        perplexity=round(ppl, 4),
        token_accuracy=round(tok_acc, 4),
        exact_match_rate=round(exact_matches / n, 4),
        mean_edit_distance=round(sum(edit_distances) / n, 2),
        syntax_valid_rate=round(syntax_hits / n, 4),
        execution_pass_rate=round(exec_hits / n, 4),
        unit_test_pass_rate=round(test_hits / n, 4),
        repair_success_rate=round(repair_hits / n, 4),
    )

    if report_path is not None:
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    return report
