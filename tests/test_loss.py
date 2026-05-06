import pytest


def test_loss_scalar_is_finite():
    pytest.importorskip("jax")
    import jax.numpy as jnp

    from src.training.loss import cross_entropy_loss

    logits = jnp.zeros((2, 4, 16))
    targets = jnp.ones((2, 4), dtype=jnp.int32)
    loss = cross_entropy_loss(logits, targets)
    assert loss.shape == ()
    assert jnp.isfinite(loss)
