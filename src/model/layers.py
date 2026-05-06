from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


def causal_mask(seq_len: int) -> jax.Array:
    return jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))


class CausalSelfAttention(nnx.Module):
    def __init__(self, d_model: int, n_heads: int, dropout_rate: float, *, rngs: nnx.Rngs):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nnx.Linear(d_model, 3 * d_model, rngs=rngs)
        self.proj = nnx.Linear(d_model, d_model, rngs=rngs)
        self.dropout = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(self, x: jax.Array, *, train: bool) -> jax.Array:
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch, seq_len, 3, self.n_heads, self.head_dim)
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = jnp.einsum("bhqd,bhkd->bhqk", q, k) / jnp.sqrt(self.head_dim)
        mask = causal_mask(seq_len)[None, None, :, :]
        att = jnp.where(mask, att, jnp.finfo(att.dtype).min)
        weights = jax.nn.softmax(att, axis=-1)
        weights = self.dropout(weights, deterministic=not train)
        y = jnp.einsum("bhqk,bhkd->bhqd", weights, v)
        y = jnp.transpose(y, (0, 2, 1, 3)).reshape(batch, seq_len, d_model)
        return self.proj(y)


class FeedForward(nnx.Module):
    def __init__(self, d_model: int, d_ff: int, dropout_rate: float, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(d_model, d_ff, rngs=rngs)
        self.fc2 = nnx.Linear(d_ff, d_model, rngs=rngs)
        self.dropout = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(self, x: jax.Array, *, train: bool) -> jax.Array:
        x = self.fc1(x)
        x = jax.nn.gelu(x)
        x = self.dropout(x, deterministic=not train)
        return self.fc2(x)


class TransformerBlock(nnx.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout_rate: float, *, rngs: nnx.Rngs):
        self.ln1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout_rate, rngs=rngs)
        self.ln2 = nnx.LayerNorm(d_model, rngs=rngs)
        self.ff = FeedForward(d_model, d_ff, dropout_rate, rngs=rngs)
        self.dropout = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(self, x: jax.Array, *, train: bool) -> jax.Array:
        x = x + self.dropout(self.attn(self.ln1(x), train=train), deterministic=not train)
        x = x + self.dropout(self.ff(self.ln2(x), train=train), deterministic=not train)
        return x
