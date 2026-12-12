"""Training engine with warmup + cosine schedule, gradient clipping, and checkpointing."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from pypatch_lm.corpus import BugSample, RepairSequenceDataset
from pypatch_lm.py_tokenizer import PythonLexemeTokenizer
from pypatch_lm.settings import ProjectConfig
from pypatch_lm.transformer import PyPatchTransformer


@dataclass
class EpochStats:
    """Metrics recorded at the end of a training epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    val_perplexity: float
    grad_norm: float
    learning_rate: float
    elapsed_sec: float


def seed_everything(seed: int) -> None:
    """Fix random seeds for reproducible CPU/GPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_scheduled_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if total_steps <= 0:
        return max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


@torch.no_grad()
def evaluate_loss(
    model: PyPatchTransformer,
    loader: DataLoader,
    pad_id: int,
    device: str,
) -> float:
    """Compute mean cross-entropy loss across a DataLoader."""
    model.eval()
    total_loss = 0.0
    batches = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        _logits, loss = model(inputs, targets=targets, pad_id=pad_id)
        if loss is not None:
            total_loss += float(loss.item())
            batches += 1
    model.train()
    return total_loss / max(1, batches)


def save_checkpoint(
    path: str | Path,
    model: PyPatchTransformer,
    tokenizer: PythonLexemeTokenizer,
    config: ProjectConfig,
    epoch: int,
    val_loss: float,
) -> None:
    """Save model weights, config, and tokenizer state into one checkpoint file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "vocab": [tokenizer.id_to_token[i] for i in range(tokenizer.vocab_size)],
    }
    torch.save(payload, target)


def load_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[PyPatchTransformer, PythonLexemeTokenizer, ProjectConfig, dict[str, Any]]:
    """Restore model, tokenizer, and config from a saved checkpoint."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    config = ProjectConfig.from_dict(payload["config"])
    tokenizer = PythonLexemeTokenizer(max_vocab_size=config.model.vocab_size)
    tokens = list(payload["vocab"])
    tokenizer.token_to_id = {tok: idx for idx, tok in enumerate(tokens)}
    tokenizer.id_to_token = {idx: tok for idx, tok in enumerate(tokens)}
    config.model.vocab_size = tokenizer.vocab_size

    model = PyPatchTransformer(config.model).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, tokenizer, config, payload


def train_model(
    config: ProjectConfig,
    train_samples: Sequence[BugSample],
    val_samples: Sequence[BugSample],
    tokenizer: PythonLexemeTokenizer,
    base_dir: str | Path = ".",
) -> dict[str, Any]:
    """Train PyPatchTransformer and save checkpoints + training summary JSON."""
    seed_everything(config.trainer.seed)
    device = config.trainer.device
    config.model.vocab_size = tokenizer.vocab_size

    train_ds = RepairSequenceDataset(train_samples, tokenizer, config.model.context_length)
    val_ds = RepairSequenceDataset(val_samples, tokenizer, config.model.context_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(config.trainer.batch_size, max(1, len(train_ds))),
        shuffle=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(config.trainer.batch_size, max(1, len(val_ds))),
        shuffle=False,
    )

    model = PyPatchTransformer(config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.trainer.learning_rate,
        weight_decay=config.trainer.weight_decay,
    )

    total_steps = max(1, config.trainer.epochs * len(train_loader))
    root = Path(base_dir)
    ckpt_dir = root / config.trainer.checkpoint_dir
    artifacts_dir = root / config.trainer.artifacts_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tokenizer.save(artifacts_dir / "tokenizer.json")
    best_val_loss = float("inf")
    history: list[EpochStats] = []
    global_step = 0

    for epoch in range(1, config.trainer.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        last_grad_norm = 0.0
        current_lr = config.trainer.learning_rate

        for inputs, targets in train_loader:
            current_lr = compute_scheduled_lr(
                step=global_step,
                total_steps=total_steps,
                warmup_steps=config.trainer.warmup_steps,
                max_lr=config.trainer.learning_rate,
                min_lr=config.trainer.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            _logits, loss = model(inputs, targets=targets, pad_id=tokenizer.pad_id)
            assert loss is not None
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.trainer.grad_clip_norm
            )
            last_grad_norm = float(grad_norm.item())
            optimizer.step()

            running_loss += float(loss.item())
            global_step += 1

        train_loss = running_loss / max(1, len(train_loader))
        val_loss = evaluate_loss(model, val_loader, pad_id=tokenizer.pad_id, device=device)
        val_ppl = math.exp(min(val_loss, 20.0))
        elapsed = time.perf_counter() - epoch_start

        stats = EpochStats(
            epoch=epoch,
            train_loss=round(train_loss, 4),
            val_loss=round(val_loss, 4),
            val_perplexity=round(val_ppl, 4),
            grad_norm=round(last_grad_norm, 4),
            learning_rate=round(current_lr, 6),
            elapsed_sec=round(elapsed, 3),
        )
        history.append(stats)

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                ckpt_dir / "best.pt",
                model=model,
                tokenizer=tokenizer,
                config=config,
                epoch=epoch,
                val_loss=val_loss,
            )

    save_checkpoint(
        ckpt_dir / "last.pt",
        model=model,
        tokenizer=tokenizer,
        config=config,
        epoch=config.trainer.epochs,
        val_loss=history[-1].val_loss if history else best_val_loss,
    )

    summary = {
        "parameter_count": model.count_parameters(),
        "vocab_size": tokenizer.vocab_size,
        "train_examples": len(train_samples),
        "val_examples": len(val_samples),
        "best_val_loss": round(best_val_loss, 4),
        "epochs": [asdict(item) for item in history],
    }
    (artifacts_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
