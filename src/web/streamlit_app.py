from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

import jax
import jax.numpy as jnp

from src.tokenizer.tokenizer import TiktokenTokenizer
from src.training.checkpointing import restore_latest_checkpoint
from src.training.train_state import initialize_model_and_optimizer
from src.model.sampling import sample_next_token

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config


DISCLAIMER = (
    "Generated text may be inaccurate and is not legal advice. Consult a qualified legal "
    "professional before relying on legal information."
)


CONFIG_PATH = "config/small_train.yaml"

@st.cache_resource
def load_generation_assets(config_path: str):
    config = load_config(config_path)
    tokenizer = TiktokenTokenizer(config.tokenizer.encoding_name)
    model, optimizer = initialize_model_and_optimizer(config)
    step = restore_latest_checkpoint(config.paths.checkpoint_dir, model, optimizer)
    if step == 0:
        raise FileNotFoundError(f"No checkpoint found in {config.paths.checkpoint_dir}")
    return config, tokenizer, model, step


def run_module(module: str, *args: str) -> str:
    python_cmd = os.environ.get("APP_PYTHON", "python")
    cmd = [python_cmd, "-m", module, "--config", CONFIG_PATH, *args]
    completed = subprocess.run(
        cmd, capture_output=True, text=True, check=False, cwd=str(PROJECT_ROOT)
    )
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(output)
    return output


def main() -> None:
    st.set_page_config(page_title="Indian Patent Law LLM", layout="wide")
    st.title("Indian Patent Law Small LLM")
    st.warning(DISCLAIMER)

    config = load_config(CONFIG_PATH)
    st.caption(f"Config: {CONFIG_PATH}")

    uploaded = st.file_uploader("Upload patent-law PDF", type=["pdf"])
    if uploaded is not None:
        config.paths.raw_data_dir.mkdir(parents=True, exist_ok=True)
        target = config.paths.raw_data_dir / uploaded.name
        target.write_bytes(uploaded.getbuffer())
        st.success(f"Saved PDF to {target}")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Run ingestion"):
            st.code(run_module("src.ingest.corpus_builder"))
    with col2:
        if st.button("Tokenize corpus"):
            st.code(run_module("src.tokenizer.dataset_builder"))
    with col3:
        if st.button("Verify batches"):
            st.code(run_module("src.data_pipeline.batch_iterator", "--verify"))

    if st.button("Start debug training"):
        st.code(run_module("src.training.trainer", "--no-resume"))

    log_path = config.paths.log_dir / "train.log"
    if log_path.exists():
        st.subheader("Latest training log")
        st.code("\n".join(log_path.read_text(encoding="utf-8").splitlines()[-25:]))

    st.subheader("Generation")
    checkpoints = sorted(
        [p for p in config.paths.checkpoint_dir.resolve().glob("step_*") if p.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    ckpt = checkpoints[-1] if checkpoints else None
    st.caption(f"Latest checkpoint: {ckpt if ckpt else 'none'}")
    prompt = st.text_area("Prompt", "The Controller may")
    max_new_tokens = st.slider("Max new tokens", 10, 120, 40)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.1)
    top_k = st.slider("Top-k", 1, 20, 1)
    top_p = st.slider("Top-p", 0.1, 1.0, 1.0)
    if st.button("Generate"):
        try:
            config, tokenizer, model, step = load_generation_assets(CONFIG_PATH)

            tokens = tokenizer.encode(prompt)
            if not tokens:
                tokens = [0]

            rng = jax.random.PRNGKey(config.project.seed)

            with st.spinner(f"Generating from checkpoint step {step}..."):
                for _ in range(max_new_tokens):
                    context = tokens[-config.model.block_size:]
                    input_ids = jnp.asarray([context], dtype=jnp.int32)

                    logits = model(input_ids, train=False)[0, -1]

                    if top_k == 1:
                        next_token = int(jnp.argmax(logits))
                    else:
                        rng, sample_rng = jax.random.split(rng)
                        next_token = int(
                            sample_next_token(
                                logits,
                                sample_rng,
                                temperature,
                                top_k or None,
                                top_p,
                            )
                        )

                    tokens.append(next_token)

            st.write(tokenizer.decode(tokens))
        except ModuleNotFoundError as exc:
            st.error(
                f"Missing dependency in this Streamlit Python environment: {exc.name}. "
                "Run `python -m streamlit run src/web/streamlit_app.py`, or install dependencies "
                "into this Python with `python -m pip install -e .`."
            )


if __name__ == "__main__":
    main()
