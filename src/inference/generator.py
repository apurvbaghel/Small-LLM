from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp

from src.config import load_config
from src.model.sampling import sample_next_token
from src.tokenizer.tokenizer import TiktokenTokenizer
from src.training.checkpointing import restore_latest_checkpoint
from src.training.train_state import initialize_model_and_optimizer


DISCLAIMER = (
    "Generated text may be inaccurate and is not legal advice. Consult a qualified legal "
    "professional before relying on legal information."
)


def generate(
    config_path: str,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.95,
    seed: int | None = None,
) -> str:
    config = load_config(config_path)
    tokenizer = TiktokenTokenizer(config.tokenizer.encoding_name)
    model, optimizer = initialize_model_and_optimizer(config)
    step = restore_latest_checkpoint(config.paths.checkpoint_dir, model, optimizer)
    if step == 0:
        raise FileNotFoundError(f"No checkpoint found in {config.paths.checkpoint_dir}")

    tokens = tokenizer.encode(prompt)
    if not tokens:
        tokens = [0]
    rng = jax.random.PRNGKey(config.project.seed if seed is None else seed)

    for _ in range(max_new_tokens):
        context = tokens[-config.model.block_size :]
        input_ids = jnp.asarray([context], dtype=jnp.int32)
        logits = model(input_ids, train=False)[0, -1]
        rng, sample_rng = jax.random.split(rng)
        next_token = int(sample_next_token(logits, sample_rng, temperature, top_k, top_p))
        tokens.append(next_token)
    return tokenizer.decode(tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    print(generate(args.config, args.prompt, args.max_new_tokens, args.temperature, args.top_k, args.top_p, args.seed))
    print()
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
