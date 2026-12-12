"""CLI entrypoint to train PyPatchTransformer on the Python repair corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pypatch_lm.corpus import build_synthetic_corpus, format_training_record, split_dataset
from pypatch_lm.engine import train_model
from pypatch_lm.py_tokenizer import PythonLexemeTokenizer
from pypatch_lm.settings import ProjectConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pypatch_lm from scratch.")
    parser.add_argument("--config", type=str, default="configs/default.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=".")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = ProjectConfig.from_json(config_path) if config_path.exists() else ProjectConfig()
    if args.epochs is not None:
        config.trainer.epochs = args.epochs

    samples = build_synthetic_corpus()
    train_samples, val_samples = split_dataset(samples, val_fraction=0.2)

    tokenizer = PythonLexemeTokenizer(max_vocab_size=config.model.vocab_size)
    tokenizer.fit(format_training_record(sample) for sample in train_samples)

    summary = train_model(
        config=config,
        train_samples=train_samples,
        val_samples=val_samples,
        tokenizer=tokenizer,
        base_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
