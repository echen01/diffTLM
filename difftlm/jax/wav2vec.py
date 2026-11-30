"""
Vocal tract encoder using a Wav2Vec2-like backbone.
"""

import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp


def apply_rotary_pos_emb(x: jax.Array, freqs_cis: jax.Array) -> jax.Array:
    """Applies rotary position embeddings to query or key states."""
    orig_dtype = x.dtype
    L = freqs_cis.shape[0]
    x_seq = x[:, -L:].astype(jnp.float32).view(jnp.complex64)
    x_seq = x_seq.reshape(x.shape[0], L, *x.shape[2:-1], -1)
    x_rot = (x_seq * freqs_cis[None, :, None, :]).view(jnp.float32).astype(orig_dtype)
    x_rot = x_rot.reshape(x.shape[0], L, *x.shape[2:])
    if L == x.shape[1]:
        return x_rot
    return jnp.concatenate([x[:, :-L], x_rot], axis=1)


def _linear_interp_matrix(src_len: int, dst_len: int) -> jax.Array:
    """Dense (src_len, dst_len) matrix equivalent to jnp.interp on [0, 1] linspaces."""
    if src_len == 1:
        return jnp.ones((1, dst_len), dtype=jnp.float32)
    pos = jnp.linspace(0.0, src_len - 1, dst_len)
    lo = jnp.minimum(jnp.floor(pos).astype(jnp.int32), src_len - 2)
    w_hi = pos - lo
    cols = jnp.arange(dst_len)
    mat = jnp.zeros((src_len, dst_len), dtype=jnp.float32)
    mat = mat.at[lo, cols].add(1.0 - w_hi)
    mat = mat.at[lo + 1, cols].add(w_hi)
    return mat


def precompute_rope_freqs_1d(dim: int, maxlen: int, theta: float = 1e4) -> jax.Array:
    """Precomputes 1D rotary position embeddings."""
    freqs = 1.0 / (theta ** (jnp.arange(0.0, dim, 2)[: (dim // 2)] / dim))
    t = jnp.arange(maxlen)
    freqs = jnp.outer(t, freqs)
    real = jnp.cos(freqs)
    imag = jnp.sin(freqs)
    freqs_cis = jax.lax.complex(real, imag)
    return freqs_cis


class RoPEAttention(nnx.Module):
    """Multi-head attention layer with Rotary Position Embeddings (RoPE)."""

    def __init__(self, dim: int, n_heads: int, rngs: nnx.Rngs):
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.wq = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)
        self.wk = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)
        self.wv = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)
        self.wo = nnx.Linear(dim, dim, use_bias=False, rngs=rngs)

        self.q_norm = nnx.RMSNorm(self.head_dim, rngs=rngs)
        self.k_norm = nnx.RMSNorm(self.head_dim, rngs=rngs)

    def __call__(self, x: jax.Array, rope_freqs: jax.Array) -> jax.Array:
        B, L, _ = x.shape

        xq = self.wq(x).reshape(B, L, self.n_heads, self.head_dim)
        xk = self.wk(x).reshape(B, L, self.n_heads, self.head_dim)
        xv = self.wv(x).reshape(B, L, self.n_heads, self.head_dim)

        xq = self.q_norm(xq)
        xk = self.k_norm(xk)

        xq = apply_rotary_pos_emb(xq, rope_freqs)
        xk = apply_rotary_pos_emb(xk, rope_freqs)

        attn = jax.nn.dot_product_attention(xq, xk, xv)
        attn = attn.reshape(B, L, self.dim)
        output = self.wo(attn)
        return output


class SwiGLUMLP(nnx.Module):
    """SwiGLU multi-layer perceptron block."""

    def __init__(self, dim: int, hidden_dim: int, rngs: nnx.Rngs):
        self.w1 = nnx.Linear(dim, hidden_dim, use_bias=False, rngs=rngs)
        self.w2 = nnx.Linear(hidden_dim, dim, use_bias=False, rngs=rngs)
        self.w3 = nnx.Linear(dim, hidden_dim, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.w2(jax.nn.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nnx.Module):
    """Transformer block using RoPE attention and SwiGLU MLP."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_ratio: float = 8 / 3,
        norm_eps: float = 1e-6,
        *,
        rngs: nnx.Rngs,
    ):
        self.dim = dim
        self.n_heads = n_heads
        self.norm_eps = norm_eps
        mlp_hidden_dim = int(self.dim * mlp_ratio)

        self.attention = RoPEAttention(dim=dim, n_heads=n_heads, rngs=rngs)
        self.mlp = SwiGLUMLP(dim=dim, hidden_dim=mlp_hidden_dim, rngs=rngs)
        self.norm1 = nnx.RMSNorm(dim, epsilon=norm_eps, rngs=rngs)
        self.norm2 = nnx.RMSNorm(dim, epsilon=norm_eps, rngs=rngs)

        # Retained for checkpoint compatibility.
        self.attn_scale = nnx.Param(jnp.zeros(dim))
        self.mlp_scale = nnx.Param(jnp.zeros(dim))

    def __call__(self, x: jax.Array, rope_freqs: jax.Array) -> jax.Array:
        x = x + self.attention(self.norm1(x), rope_freqs)
        x = x + self.mlp(self.norm2(x))
        return x


@nnx.scan(in_axes=(nnx.Carry, None, 0), out_axes=nnx.Carry)
def _scan_transformer_blocks(
    x: jax.Array, rope_freqs: jax.Array, layer: TransformerBlock
) -> jax.Array:
    return layer(x, rope_freqs)


class Wav2VecBlock(nnx.Module):
    """1D Convolution block with RMS normalization and GELU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        rngs: nnx.Rngs,
    ):
        self.conv = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            kernel_init=jax.nn.initializers.kaiming_normal(),
            strides=stride,
            padding=padding,
            rngs=rngs,
        )

        self.norm = nnx.RMSNorm(
            num_features=out_channels, epsilon=1e-6, dtype=jnp.float32, rngs=rngs
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.conv(x)
        x = self.norm(x)
        x = jax.nn.gelu(x)
        return x


class Wav2VecEncoder(nnx.Module):
    """Encode (batch, samples) waveforms into frame features and auxiliary tokens.

    The convolutional stack uses a 400-sample receptive field and 320-sample stride.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 512,
        *,
        dim: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        n_aux: int = 2,
        aux_dim: int = 1,
        n_registers: int = 4,
        max_len: int = 150,
        rngs: nnx.Rngs,
    ):
        self.n_registers = n_registers
        self.n_aux = n_aux
        self.aux_dim = aux_dim

        self.block1 = Wav2VecBlock(
            in_channels, 512, kernel_size=10, stride=5, rngs=rngs
        )
        self.block2 = Wav2VecBlock(512, 512, kernel_size=3, stride=2, rngs=rngs)
        self.block3 = Wav2VecBlock(512, 512, kernel_size=3, stride=2, rngs=rngs)
        self.block4 = Wav2VecBlock(512, 512, kernel_size=3, stride=2, rngs=rngs)
        self.block5 = Wav2VecBlock(512, 512, kernel_size=3, stride=2, rngs=rngs)
        self.block6 = Wav2VecBlock(512, 512, kernel_size=2, stride=2, rngs=rngs)
        self.block7 = Wav2VecBlock(512, dim, kernel_size=2, stride=2, rngs=rngs)

        @nnx.split_rngs(splits=n_layers)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_transformer_block(rngs: nnx.Rngs):
            return TransformerBlock(
                dim=dim,
                n_heads=n_heads,
                norm_eps=1e-6,
                mlp_ratio=8 / 3,
                rngs=rngs,
            )

        self.blocks = create_transformer_block(rngs)
        self.rope_freqs = nnx.Variable(
            precompute_rope_freqs_1d(dim // n_heads, max_len)
        )

        token_initializer = jax.nn.initializers.normal(stddev=1 / math.sqrt(dim))

        self.register_tokens = nnx.Param(
            token_initializer(key=rngs.params(), shape=(1, n_registers, dim))
        )
        self.aux_tokens = nnx.Param(
            token_initializer(key=rngs.params(), shape=(1, n_aux, dim))
        )

        self.fc = nnx.Linear(dim, out_channels, rngs=rngs)
        self.fc_aux = nnx.List(
            [nnx.Linear(dim, aux_dim, rngs=rngs) for _ in range(n_aux)]
        )
        # Retained for checkpoint compatibility.
        self.norm_out = nnx.RMSNorm(dim, rngs=rngs)
        self.norm_aux = nnx.RMSNorm(dim, rngs=rngs)

    @staticmethod
    def transformer(x, rope_freqs, layers):
        return _scan_transformer_blocks(x, rope_freqs, layers)

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = x[..., jnp.newaxis]

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)

        B, L, D = x.shape
        if L > self.rope_freqs.shape[0]:
            raise ValueError(
                f"Sequence length {L} exceeds precomputed rope_freqs length {self.rope_freqs.shape[0]}"
            )

        aux_tokens = jnp.broadcast_to(self.aux_tokens[...], (B, self.n_aux, D))
        register_tokens = jnp.broadcast_to(
            self.register_tokens[...], (B, self.n_registers, D)
        )

        x = jnp.concatenate([aux_tokens, register_tokens, x], axis=1)
        x = self.transformer(x, self.rope_freqs[:L], self.blocks)

        aux = x[:, : self.n_aux]
        aux = self.norm_aux(aux)
        aux = jnp.concatenate(
            [self.fc_aux[i](aux[:, i : i + 1]) for i in range(self.n_aux)], axis=1
        )

        x = x[:, self.n_aux + self.n_registers :]
        x = nnx.leaky_relu(x)
        x = self.fc(x)

        return x, aux


class Wav2VecVocalEncoder(nnx.Module):
    """Map waveforms to tract areas, glottal opening, F0, RMS, area scale and tract length."""

    def __init__(
        self,
        in_channels: int,
        n_windows: int,
        N: int = 2,
        x_coords: int = 20,
        n_levels: int = 3,
        *,
        rngs: nnx.Rngs,
    ):
        self.N = N
        self.n_windows = n_windows
        self.n_levels = n_levels
        self.x_coords = x_coords
        self.level_sizes = [N * 2**i for i in range(self.n_levels)]
        self.N_tot = sum(self.level_sizes)

        self.wav2vec = Wav2VecEncoder(
            in_channels,
            self.N_tot + 3,
            n_layers=12,
            dim=768,
            n_heads=12,
            n_registers=4,
            n_aux=2,
            aux_dim=1,
            rngs=rngs,
        )

    def __call__(
        self, x: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        grids, aux = self.wav2vec(x)

        tract_length = jax.nn.sigmoid(aux[:, 0, 0]) * 6 + 13
        s0 = jax.nn.sigmoid(aux[:, 1]) * 2 + 0.5

        glottal_grids = grids[:, :, -3:]
        grids = grids[:, :, :-3] * 0.1
        rms = jax.nn.sigmoid(glottal_grids[:, :, 0] + 1)

        semitone_shift = jax.nn.tanh(glottal_grids[:, :, 1] * 5) * 6

        # f0 prediction is unused, but kept for backward compatibility
        f0s = 250 * 2 ** (semitone_shift / 12)
        glottis_opening = jax.nn.sigmoid(glottal_grids[:, :, 2] - 4)

        B, T, _ = grids.shape

        # Sum multi-level spatial linear interpolations in a single matmul.
        spatial_weights = jnp.concatenate(
            [_linear_interp_matrix(n, self.x_coords) for n in self.level_sizes], axis=0
        ).astype(grids.dtype)
        values = jnp.matmul(grids, spatial_weights, precision=jax.lax.Precision.HIGHEST)
        S = jnp.concatenate(
            [jnp.ones((B, T, 1), dtype=values.dtype), 1.0 + values], axis=-1
        )
        S = nnx.softplus(S)

        # Linearly resample along time (T -> n_windows) without transposes or searchsorted.
        if T == 1:
            S = jnp.broadcast_to(S, (B, self.n_windows, self.x_coords + 1))
        else:
            pos = jnp.linspace(0.0, T - 1, self.n_windows)
            lo = jnp.minimum(jnp.floor(pos).astype(jnp.int32), T - 2)
            w = (pos - lo)[None, :, None].astype(S.dtype)
            S = S[:, lo, :] * (1.0 - w) + S[:, lo + 1, :] * w

        S = S * s0[..., jnp.newaxis]
        S = S.clip(min=0.01, max=16)

        return S, glottis_opening, f0s, rms, s0, tract_length
