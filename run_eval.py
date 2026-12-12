"""CLI entrypoint to evaluate a trained pypatch_lm checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pypatch_lm.corpus import build_synthetic_corpus, split_dataset
from pypatch_lm.engine import load_checkpoint
from pypatch_lm.metrics import evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a pypatch_lm checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--report", type=str, default="artifacts/eval_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt}. Run `python run_train.py` first."
        )

    model, tokenizer, config, _meta = load_checkpoint(ckpt)
    _train_samples, val_samples = split_dataset(build_synthetic_corpus(), val_fraction=0.2)

    report = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        samples=val_samples,
        repair_spec=config.repair,
        device=config.trainer.device,
        report_path=args.report,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
