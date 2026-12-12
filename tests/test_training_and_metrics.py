"""End-to-end tests for training, checkpoint reload, and evaluation metrics."""

from pypatch_lm.corpus import build_synthetic_corpus, format_training_record, split_dataset
from pypatch_lm.engine import load_checkpoint, train_model
from pypatch_lm.metrics import evaluate_model, levenshtein_distance
from pypatch_lm.py_tokenizer import PythonLexemeTokenizer
from pypatch_lm.settings import ModelSpec, ProjectConfig, RepairSpec, TrainerSpec


def test_levenshtein_distance() -> None:
    assert levenshtein_distance("abc", "abc") == 0
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("", "py") == 2


def test_end_to_end_train_and_eval(tmp_path) -> None:
    samples = build_synthetic_corpus()[:6]
    train_samples, val_samples = split_dataset(samples, val_fraction=0.33)

    cfg = ProjectConfig(
        model=ModelSpec(
            vocab_size=256,
            embed_dim=32,
            num_heads=4,
            num_layers=1,
            mlp_dim=64,
            context_length=96,
            dropout=0.0,
        ),
        trainer=TrainerSpec(
            seed=7,
            batch_size=2,
            epochs=2,
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            warmup_steps=1,
            device="cpu",
        ),
        repair=RepairSpec(max_new_tokens=24, temperature=0.0, top_k=5, max_iterations=1),
    )

    tokenizer = PythonLexemeTokenizer(max_vocab_size=cfg.model.vocab_size)
    tokenizer.fit(format_training_record(s) for s in train_samples)

    summary = train_model(
        config=cfg,
        train_samples=train_samples,
        val_samples=val_samples,
        tokenizer=tokenizer,
        base_dir=tmp_path,
    )
    assert len(summary["epochs"]) == 2
    best_ckpt = tmp_path / "checkpoints" / "best.pt"
    assert best_ckpt.exists()

    model, loaded_tok, loaded_cfg, _meta = load_checkpoint(best_ckpt)
    report_path = tmp_path / "artifacts" / "eval_report.json"
    report = evaluate_model(
        model=model,
        tokenizer=loaded_tok,
        samples=val_samples,
        repair_spec=loaded_cfg.repair,
        report_path=report_path,
    )
    assert report.examples_evaluated == len(val_samples)
    assert report.val_loss > 0.0
    assert report_path.exists()
