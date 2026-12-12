# pypatch_lm

A compact, from-scratch decoder-only Transformer in PyTorch for Python bug repair and execution-verified iterative patching.

`pypatch_lm` is built as an educational, end-to-end research prototype without pretrained LLM weights or high-level Transformer wrappers (`nn.Transformer`, `nn.MultiheadAttention`, and `nn.LayerNorm` are not used).

---

## Architecture Overview

```text
Buggy Python + Note + Error + Unit Tests
                   |
                   v
       PythonLexemeTokenizer (tokenize + <indent>/<dedent>)
                   |
                   v
      PyPatchTransformer (Pre-LN Decoder Blocks)
       - ManualLayerNorm
       - CausalSelfAttention (explicit Q/K/V + tril mask)
       - PositionWiseMLP + ManualGELU
       - Weight-tied LM Head
                   |
                   v
        Autoregressive Patch Generation
                   |
                   v
     Isolated Subprocess Verifier (temp dir)
       1. compile() syntax check
       2. subprocess execution (timeout-guarded)
       3. unit-test assertions
                   |
         [pass]----+----[fail -> feed error back up to max_iterations]
```

---

## Repository Layout

```text
pypatch_lm/
├── configs/
│   └── default.json              # Model, training, and repair hyperparameters
├── pypatch_lm/
│   ├── __init__.py
│   ├── settings.py               # Typed dataclasses and JSON config I/O
│   ├── py_tokenizer.py           # Indentation-aware Python lexeme tokenizer
│   ├── transformer.py            # From-scratch causal Transformer blocks
│   ├── corpus.py                 # Synthetic Python bug-repair tasks & Dataset
│   ├── verifier.py               # Subprocess verification & iterative repair loop
│   ├── engine.py                 # Warmup + cosine trainer & checkpointing
│   ├── metrics.py                # LM, Levenshtein, syntax, exec & test metrics
│   └── ui.py                     # Streamlit interactive workbench
├── tests/
│   ├── test_tokenizer.py
│   ├── test_transformer.py
│   ├── test_verifier_and_corpus.py
│   └── test_training_and_metrics.py
├── run_train.py                  # Training CLI
├── run_eval.py                   # Evaluation CLI
├── streamlit_app.py              # Streamlit launcher
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the test suite

```bash
python -m pytest -q
```

### 3. Train the tiny Transformer from scratch

```bash
python run_train.py --config configs/default.json
```

This writes checkpoints to `checkpoints/` and training history + tokenizer vocabulary to `artifacts/`.

### 4. Evaluate language modeling and execution-based repair

```bash
python run_eval.py --checkpoint checkpoints/best.pt --report artifacts/eval_report.json
```

Evaluation tracks two tiers of metrics:
- **Language-modeling & text metrics:** validation loss, perplexity, token accuracy, exact match rate, and mean Levenshtein distance.
- **Execution metrics:** syntax validity rate, runtime execution pass rate, unit-test pass rate, and iterative repair success rate.

### 5. Launch the Streamlit UI

```bash
streamlit run streamlit_app.py
```

---

## Design Notes & Limitations

- **Research prototype scale:** The default model (`2` layers, `4` heads, `embed_dim=64`, `context_length=160`) and the built-in 20-task synthetic dataset are intentionally small so the entire training, evaluation, and verification pipeline runs on a CPU in seconds.
- **Subprocess isolation:** `pypatch_lm/verifier.py` runs candidate code in a fresh `tempfile.TemporaryDirectory` via `python -I` with a timeout. It is meant for controlled local experiments, not untrusted multi-tenant code execution (use containers/VMs for untrusted inputs).

---

## License

MIT License — see [LICENSE](LICENSE).
