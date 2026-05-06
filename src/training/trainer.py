from __future__ import annotations

import argparse
import json
import time

import jax.numpy as jnp

from src.config import load_config
from src.data_pipeline.grain_dataset import BatchConfig, create_grain_iterator, load_sequence_dataset
from src.training.checkpointing import restore_latest_checkpoint, save_checkpoint
from src.training.eval import evaluate
from src.training.train_state import initialize_model_and_optimizer
from src.training.train_step import train_step
from src.utils.logging import setup_logging


def _load_tokenizer_metadata(path):
    metadata_path = path / "tokenizer_metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {}


def run_training(config_path: str, resume: bool = True) -> None:
    config = load_config(config_path)
    logger = setup_logging(config.paths.log_dir, "train.log")
    logger.info("Starting training with config %s", config_path)

    train_dataset = load_sequence_dataset(config.paths.tokenized_data_dir / "train_tokens.npy", config.model.block_size)
    train_iter = create_grain_iterator(
        train_dataset,
        BatchConfig(config.model.block_size, config.training.batch_size, config.project.seed, True),
    )
    val_iter = None
    val_path = config.paths.tokenized_data_dir / "val_tokens.npy"
    if val_path.exists():
        try:
            val_dataset = load_sequence_dataset(val_path, config.model.block_size)
            val_iter = create_grain_iterator(
                val_dataset,
                BatchConfig(config.model.block_size, config.training.batch_size, config.project.seed, False),
            )
        except ValueError:
            logger.warning("Validation split is too small; skipping validation.")

    model, optimizer = initialize_model_and_optimizer(config)
    start_step = restore_latest_checkpoint(config.paths.checkpoint_dir, model, optimizer) if resume else 0
    tokenizer_metadata = _load_tokenizer_metadata(config.paths.tokenized_data_dir)

    last_time = time.time()
    for step in range(start_step + 1, config.training.max_steps + 1):
        raw_batch = next(train_iter)
        batch = {
            "input_ids": jnp.asarray(raw_batch["input_ids"]),
            "target_ids": jnp.asarray(raw_batch["target_ids"]),
        }
        metrics = train_step(model, optimizer, batch)

        if step % config.training.log_every_steps == 0 or step == 1:
            now = time.time()
            tokens = config.training.batch_size * config.model.block_size * config.training.log_every_steps
            tok_s = tokens / max(now - last_time, 1e-6)
            last_time = now
            logger.info(
                "step=%d loss=%.4f ppl=%.2f grad_norm=%.4f tokens_per_second=%.1f",
                step,
                float(metrics["loss"]),
                float(metrics["perplexity"]),
                float(metrics["grad_norm"]),
                tok_s,
            )

        if val_iter is not None and step % config.training.eval_every_steps == 0:
            val_loss = evaluate(model, val_iter)
            if val_loss is not None:
                logger.info("step=%d val_loss=%.4f", step, val_loss)

        if step % config.training.save_every_steps == 0:
            path = save_checkpoint(
                model,
                optimizer,
                config,
                tokenizer_metadata,
                config.paths.checkpoint_dir,
                step,
                config.training.keep_last_checkpoints,
            )
            logger.info("saved checkpoint: %s", path)

    path = save_checkpoint(
        model,
        optimizer,
        config,
        tokenizer_metadata,
        config.paths.checkpoint_dir,
        config.training.max_steps,
        config.training.keep_last_checkpoints,
    )
    logger.info("Training complete. Final checkpoint: %s", path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_training(args.config, resume=not args.no_resume)


if __name__ == "__main__":
    main()
