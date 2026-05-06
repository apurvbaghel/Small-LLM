from __future__ import annotations

from collections.abc import Iterator

import jax.numpy as jnp

from src.training.loss import cross_entropy_loss


def evaluate(model, iterator: Iterator[dict], num_batches: int = 5) -> float | None:
    losses = []
    for _ in range(num_batches):
        try:
            batch = next(iterator)
        except StopIteration:
            break
        logits = model(jnp.asarray(batch["input_ids"]), train=False)
        loss = cross_entropy_loss(logits, jnp.asarray(batch["target_ids"]))
        losses.append(float(loss))
    if not losses:
        return None
    return float(sum(losses) / len(losses))
