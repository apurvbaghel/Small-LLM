from __future__ import annotations

import jax
import jax.numpy as jnp
import optax


def cross_entropy_loss(logits: jax.Array, target_ids: jax.Array) -> jax.Array:
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = target_ids.reshape(-1)
    labels = jax.nn.one_hot(flat_targets, vocab_size)
    return optax.softmax_cross_entropy(flat_logits, labels).mean()


def safe_perplexity(loss: jax.Array) -> jax.Array:
    return jnp.exp(jnp.clip(loss, 0.0, 20.0))
