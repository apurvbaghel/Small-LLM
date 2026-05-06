import pytest


def test_one_train_step_runs():
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    import jax.numpy as jnp

    from src.config.settings import AppConfig
    from src.training.train_state import initialize_model_and_optimizer
    from src.training.train_step import train_step

    config = AppConfig.model_validate(
        {
            "project": {"name": "test", "seed": 0},
            "paths": {
                "raw_data_dir": "data/raw",
                "processed_data_dir": "data/processed",
                "tokenized_data_dir": "data/tokenized",
                "checkpoint_dir": "checkpoints/test",
                "log_dir": "logs",
            },
            "tokenizer": {"encoding_name": "cl100k_base"},
            "model": {
                "block_size": 8,
                "vocab_size": 128,
                "n_layers": 1,
                "n_heads": 2,
                "d_model": 16,
                "d_ff": 32,
                "dropout_rate": 0.0,
            },
            "training": {
                "batch_size": 2,
                "max_steps": 1,
                "learning_rate": 0.001,
                "weight_decay": 0.0,
                "grad_clip_norm": 1.0,
                "warmup_steps": 0,
                "train_split": 0.9,
                "log_every_steps": 1,
                "eval_every_steps": 1,
                "save_every_steps": 1,
                "keep_last_checkpoints": 1,
            },
        }
    )
    model, optimizer = initialize_model_and_optimizer(config)
    batch = {
        "input_ids": jnp.ones((2, 8), dtype=jnp.int32),
        "target_ids": jnp.ones((2, 8), dtype=jnp.int32),
    }
    metrics = train_step(model, optimizer, batch)
    assert "loss" in metrics
    assert jnp.isfinite(metrics["loss"])
