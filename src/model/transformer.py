from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from src.config.settings import ModelConfig
from src.model.layers import TransformerBlock


class DecoderOnlyTransformerLM(nnx.Module):
    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs):
        self.config = config
        self.token_embed = nnx.Embed(config.vocab_size, config.d_model, rngs=rngs)
        self.position_embed = nnx.Embed(config.block_size, config.d_model, rngs=rngs)
        self.blocks = nnx.List([
            TransformerBlock(
                config.d_model,
                config.n_heads,
                config.d_ff,
                config.dropout_rate,
                rngs=rngs,
            )
            for _ in range(config.n_layers)
        ])
        self.ln_f = nnx.LayerNorm(config.d_model, rngs=rngs)
        self.lm_head = nnx.Linear(config.d_model, config.vocab_size, use_bias=False, rngs=rngs)

    def __call__(self, input_ids: jax.Array, *, train: bool = False) -> jax.Array:
        batch, seq_len = input_ids.shape
        if seq_len > self.config.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size={self.config.block_size}")
        positions = jnp.arange(seq_len)[None, :]
        x = self.token_embed(input_ids) + self.position_embed(positions)
        for block in self.blocks:
            x = block(x, train=train)
        return self.lm_head(self.ln_f(x))
