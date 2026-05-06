from __future__ import annotations

from flax import nnx
import optax

from src.config.settings import AppConfig
from src.model.transformer import DecoderOnlyTransformerLM


def build_learning_rate_schedule(config: AppConfig):
    if config.training.warmup_steps <= 0:
        return config.training.learning_rate
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.training.learning_rate,
        warmup_steps=config.training.warmup_steps,
        decay_steps=max(config.training.max_steps, config.training.warmup_steps + 1),
        end_value=config.training.learning_rate * 0.1,
    )


def build_optimizer(config: AppConfig) -> optax.GradientTransformation:
    schedule = build_learning_rate_schedule(config)
    return optax.chain(
        optax.clip_by_global_norm(config.training.grad_clip_norm),
        optax.adamw(learning_rate=schedule, weight_decay=config.training.weight_decay),
    )


def initialize_model_and_optimizer(config: AppConfig):
    model = DecoderOnlyTransformerLM(config.model, rngs=nnx.Rngs(config.project.seed))
    optimizer = nnx.Optimizer(model, build_optimizer(config), wrt=nnx.Param)
    return model, optimizer
