from __future__ import annotations

import jax
import jax.numpy as jnp


def top_k_filter(logits: jax.Array, top_k: int | None) -> jax.Array:
    if top_k is None or top_k <= 0:
        return logits
    values, _ = jax.lax.top_k(logits, min(top_k, logits.shape[-1]))
    cutoff = values[..., -1, None]
    return jnp.where(logits < cutoff, -jnp.inf, logits)


def top_p_filter(logits: jax.Array, top_p: float | None) -> jax.Array:
    if top_p is None or top_p <= 0.0 or top_p >= 1.0:
        return logits
    sorted_idx = jnp.argsort(logits)[::-1]
    sorted_logits = logits[sorted_idx]
    probs = jax.nn.softmax(sorted_logits)
    cumulative = jnp.cumsum(probs)
    keep = cumulative <= top_p
    keep = keep.at[0].set(True)
    filtered_sorted = jnp.where(keep, sorted_logits, -jnp.inf)
    return jnp.full_like(logits, -jnp.inf).at[sorted_idx].set(filtered_sorted)


def sample_next_token(
    logits: jax.Array,
    rng: jax.Array,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> jax.Array:
    temperature = max(float(temperature), 1e-5)
    logits = logits / temperature
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    return jax.random.categorical(rng, logits)
