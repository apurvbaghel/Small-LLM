import pytest


def test_model_forward_shape():
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    import jax.numpy as jnp
    from flax import nnx

    from src.config.settings import ModelConfig
    from src.model.transformer import DecoderOnlyTransformerLM

    config = ModelConfig(
        block_size=8,
        vocab_size=128,
        n_layers=1,
        n_heads=2,
        d_model=16,
        d_ff=32,
        dropout_rate=0.0,
    )
    model = DecoderOnlyTransformerLM(config, rngs=nnx.Rngs(0))
    logits = model(jnp.ones((2, 8), dtype=jnp.int32), train=False)
    assert logits.shape == (2, 8, 128)
