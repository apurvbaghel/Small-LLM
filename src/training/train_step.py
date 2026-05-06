from __future__ import annotations

from flax import nnx
import jax.numpy as jnp
import optax

from src.training.loss import cross_entropy_loss, safe_perplexity


@nnx.jit
def train_step(model, optimizer, batch):
    def loss_fn(m):
        logits = m(batch["input_ids"], train=True)
        return cross_entropy_loss(logits, batch["target_ids"])

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    grad_norm = optax.global_norm(grads)
    optimizer.update(model, grads)
    return {
        "loss": loss,
        "perplexity": safe_perplexity(loss),
        "grad_norm": grad_norm,
        "learning_rate": jnp.asarray(0.0),
    }
