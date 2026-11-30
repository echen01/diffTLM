"""Vision transformer and shared neural network exports."""

import math
from typing import Tuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from .wav2vec import (
    RoPEAttention,
    SwiGLUMLP,
    TransformerBlock,
    Wav2VecBlock,
    Wav2VecEncoder,
    Wav2VecVocalEncoder,
    apply_rotary_pos_emb,
    precompute_rope_freqs_1d,
)


def precompute_rope_freqs_2d(dim: int, maxlen: int, theta: float = 1e4) -> jax.Array:
    """Precomputes 2D rotary position embeddings."""
    dim = dim // 2
    T = int(maxlen**0.5)
    freqs = 1.0 / (theta ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    positions = jnp.arange(T, dtype=jnp.float32)
    freqs_h = jnp.einsum("i,j->ij", positions, freqs)
    freqs_w = jnp.einsum("i,j->ij", positions, freqs)
    freqs = jnp.concatenate(
        [
            jnp.tile(freqs_h[:, None, :], (1, T, 1)),
            jnp.tile(freqs_w[None, :, :], (T, 1, 1)),
        ],
        axis=-1,
    )
    real = jnp.cos(freqs).reshape(maxlen, dim)
    imag = jnp.sin(freqs).reshape(maxlen, dim)
    return jax.lax.complex(real, imag)


class BottleneckPatchEmbedder(nnx.Module):
    """Splits images into patches and projects them to a model dimension."""

    def __init__(
        self,
        input_size: tuple[int, int],
        patch_size: tuple[int, int],
        pca_channels: int,
        in_channels: int,
        dim: int,
        rngs: nnx.Rngs,
    ):
        self.proj1 = nnx.Conv(
            in_channels,
            pca_channels,
            kernel_size=patch_size,
            strides=patch_size,
            kernel_init=jax.nn.initializers.xavier_uniform(
                in_axis=(0, 1, 2), out_axis=-1
            ),
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        self.proj2 = nnx.Conv(
            pca_channels,
            dim,
            kernel_size=(1, 1),
            strides=(1, 1),
            kernel_init=jax.nn.initializers.xavier_uniform(
                in_axis=(0, 1, 2), out_axis=-1
            ),
            bias_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        B, H, W, C = x.shape
        x = self.proj2(self.proj1(x))
        x = x.reshape(B, -1, x.shape[3])
        return x


class VisionTransformer(nnx.Module):
    """Vision Transformer module with rotary embeddings."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        input_size: int,
        patch_size: int,
        dim: int,
        n_layers: int,
        n_heads: int,
        n_aux: int,
        n_registers: int,
        rngs: nnx.Rngs,
    ):
        self.patch_size = patch_size
        self.n_aux = n_aux
        self.n_registers = n_registers
        self.n_patches = (input_size // patch_size) ** 2

        @nnx.split_rngs(splits=n_layers)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_transformer_block(rngs: nnx.Rngs):
            return TransformerBlock(
                dim=dim,
                n_heads=n_heads,
                norm_eps=1e-6,
                rngs=rngs,
            )

        self.blocks = create_transformer_block(rngs)
        self.x_embedder = BottleneckPatchEmbedder(
            input_size=(input_size, input_size),
            patch_size=(patch_size, patch_size),
            pca_channels=128,
            in_channels=in_channels,
            dim=dim,
            rngs=rngs,
        )

        self.rope_freqs = precompute_rope_freqs_2d(dim // n_heads, self.n_patches)
        self.rope_freqs = nnx.Variable(self.rope_freqs)

        token_initializer = jax.nn.initializers.normal(stddev=1 / math.sqrt(dim))

        self.register_tokens = nnx.Param(
            token_initializer(key=rngs.params(), shape=(1, n_registers, dim))
        )
        self.aux_tokens = nnx.Param(
            token_initializer(key=rngs.params(), shape=(1, n_aux, dim))
        )

        self.total_tokens = n_aux + n_registers + self.n_patches

        self.fc = nnx.Linear(dim, out_channels, rngs=rngs)
        self.fc_aux = nnx.Linear(dim, out_channels, rngs=rngs)
        self.norm_out = nnx.RMSNorm(dim, rngs=rngs)
        self.norm_aux = nnx.RMSNorm(dim, rngs=rngs)

    @staticmethod
    def transformer(x, rope_freqs, layers):
        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
        def transformer(x, layer):
            x = layer(x, rope_freqs)
            return x

        return transformer(x, layers)

    def __call__(self, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
        x = self.x_embedder(x)
        B, L, D = x.shape

        aux_tokens = jnp.broadcast_to(self.aux_tokens.value, (B, self.n_aux, D))
        register_tokens = jnp.broadcast_to(
            self.register_tokens.value, (B, self.n_registers, D)
        )

        x = jnp.concatenate([aux_tokens, register_tokens, x], axis=1)
        x = self.transformer(x, self.rope_freqs[:L], self.blocks)

        aux = x[:, : self.n_aux]
        aux = self.norm_aux(aux)
        aux = self.fc_aux(aux)

        x = x[:, self.n_aux + self.n_registers :]
        x = self.norm_out(x)
        x = self.fc(x)

        return x, aux
