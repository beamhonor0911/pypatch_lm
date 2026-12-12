"""Interactive Streamlit workbench for pypatch_lm."""

from __future__ import annotations

from pathlib import Path

from pypatch_lm.corpus import build_synthetic_corpus
from pypatch_lm.engine import load_checkpoint
from pypatch_lm.settings import ProjectConfig
from pypatch_lm.verifier import run_iterative_repair


def render_app() -> None:
    """Render the Streamlit interface for interactive Python code repair."""
    import streamlit as st

    st.set_page_config(page_title="pypatch_lm Workbench", layout="wide")
    st.title("pypatch_lm — Tiny Python Code-Repair Transformer")
    st.caption(
        "From-scratch PyTorch decoder-only Transformer with subprocess-verified iterative patching."
    )

    samples = build_synthetic_corpus()
    sample_map = {sample.sample_id: sample for sample in samples}

    with st.sidebar:
        st.header("Configuration")
        ckpt_path = st.text_input("Checkpoint path", value="checkpoints/best.pt")
        max_iters = st.slider("Max repair iterations", min_value=1, max_value=5, value=3)
        temperature = st.slider("Sampling temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
        top_k = st.slider("Top-k sampling", min_value=1, max_value=50, value=20)
        selected_id = st.selectbox("Load sample bug", options=["custom"] + list(sample_map.keys()))

    preset = sample_map.get(selected_id) if selected_id != "custom" else None
    default_buggy = (
        preset.buggy_code
        if preset
        else "def sum_to_n(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total"
    )
    default_desc = preset.description if preset else "Include n in the cumulative sum."
    default_err = preset.error_trace if preset else "AssertionError: expected 15, got 10"
    default_tests = preset.tests if preset else "assert sum_to_n(5) == 15\nassert sum_to_n(0) == 0"

    col_in, col_out = st.columns(2)
    with col_in:
        buggy_code = st.text_area("Buggy Python Code", value=default_buggy, height=200)
        description = st.text_input("Bug Description", value=default_desc)
        error_trace = st.text_input("Error / Traceback", value=default_err)
        unit_tests = st.text_area("Unit Tests", value=default_tests, height=130)
        run_btn = st.button("Generate & Verify Patch", type="primary")

    with col_out:
        if run_btn:
            ckpt_file = Path(ckpt_path)
            if not ckpt_file.exists():
                st.error(
                    f"Checkpoint not found at `{ckpt_file}`. Run `python run_train.py` first."
                )
                return

            model, tokenizer, config, _meta = load_checkpoint(ckpt_file)
            config.repair.max_iterations = max_iters
            config.repair.temperature = temperature
            config.repair.top_k = top_k

            result = run_iterative_repair(
                buggy_code=buggy_code,
                description=description,
                error_trace=error_trace,
                tests=unit_tests,
                repair_spec=config.repair,
                model=model,
                tokenizer=tokenizer,
                device=config.trainer.device,
            )

            if result.succeeded:
                st.success(f"Patch verified in {len(result.attempts)} iteration(s).")
            else:
                st.warning("Model did not produce a passing patch within iteration budget.")

            st.subheader("Final Candidate")
            st.code(result.final_code or "# <empty>", language="python")

            if result.diff_text:
                st.subheader("Unified Diff")
                st.code(result.diff_text, language="diff")

            st.subheader("Iteration Trace")
            for attempt in result.attempts:
                status = "PASS" if attempt.outcome.passed else "FAIL"
                with st.expander(f"Iteration {attempt.iteration} — {status}"):
                    st.code(attempt.candidate_code or "# <empty>", language="python")
                    st.json(
                        {
                            "syntax_ok": attempt.outcome.syntax_ok,
                            "exec_ok": attempt.outcome.exec_ok,
                            "tests_ok": attempt.outcome.tests_ok,
                            "error_summary": attempt.outcome.error_summary,
                        }
                    )
        else:
            default_cfg = ProjectConfig()
            st.info(
                f"Default architecture: {default_cfg.model.num_layers} layers, "
                f"{default_cfg.model.num_heads} heads, d_model={default_cfg.model.embed_dim}."
            )
