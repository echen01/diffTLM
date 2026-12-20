"""Train or fine-tune the Wav2VecVocalEncoder autoencoder

Supports single-GPU and multi-GPU data-parallel training.

Run from the repository directory (fine-tuning from a pretrained checkpoint):

    uv run python -m difftlm.jax.train_autoencoder \
        --train-dir /path/to/train_audio \
        --val-dir /path/to/val_audio \
        --from-pretrained weights/difftlm-english.safetensors \
        --devices 0 1 2 3 \
        --batch-size 32 \
        --output outputs/train_autoencoder
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import threading
from time import perf_counter

from typing import get_args

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import optax
from safetensors.numpy import save_file
from scipy.signal import resample_poly
import soundfile as sf
from swift_f0 import SwiftF0
import tyro

from .glottis import lf_pulse
from .infer_autoencoder import (
    Language,
    TRACT_LENGTH_CM,
    _path_to_key,
    load_autoencoder,
    resolve_checkpoint,
)
from .loss import MultiResolutionSTFTLoss
from .tract import SimulatorOptions, TransmissionLineSimulator
from .wav2vec import Wav2VecVocalEncoder

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
_WORKER_LOCAL = threading.local()


@dataclass
class TrainOptions:
    """Train or fine-tune Wav2VecVocalEncoder through the differentiable vocal-tract simulator."""

    train_dir: Path
    """Directory of training audio files (searched recursively)."""
    val_dir: Path | None = None
    """Optional directory of validation audio files (searched recursively)."""
    output: Path = Path("outputs/train_autoencoder")
    """Output directory for checkpoints, config, and training logs."""
    from_pretrained: str | None = None
    """Optional checkpoint to fine-tune from: a local .safetensors path or a language name (e.g. 'english') from emc348/difftlm."""
    devices: tuple[int, ...] | None = None
    """Device indices to train on, e.g. `--devices 0` or `--devices 0 1 2 3` (uses all visible devices if omitted)."""
    steps: int = 6000
    """Total number of optimizer steps."""
    batch_size: int = 8
    """Global batch size per optimizer step (must be divisible by number of devices)."""
    learning_rate: float = 1e-4
    """Peak AdamW learning rate."""
    warmup_steps: int = 500
    """Linear warmup steps from 1e-6 to learning_rate."""
    grad_clip: float = 10.0
    """Global gradient norm clipping threshold."""
    weight_decay: float = 0.0
    """AdamW weight decay."""
    eval_every: int = 500
    """Run validation (if val_dir is set) and save checkpoints every N steps."""
    log_every: int = 25
    """Log training loss and throughput every N steps."""
    max_val_clips: int = 200
    """Maximum validation clips to evaluate (evenly subsampled when val_dir is larger)."""
    SR: int = 16000
    """Target sample rate (Hz); audio at other sample rates is resampled on the fly."""
    chunk_seconds: float = 3.0
    """Audio crop duration (s) fed to the encoder and simulator."""
    num_workers: int = 8
    """Background CPU worker threads for audio loading and SwiftF0 pitch extraction (0 = synchronous)."""
    seed: int = 42
    """PRNG seed."""
    jax_cache_dir: Path | None = None
    """Optional persistent JAX compilation cache directory."""


def select_devices(device_ids: tuple[int, ...] | None) -> list[jax.Device]:
    """Select JAX devices, restricting CUDA_VISIBLE_DEVICES when called before backend init."""
    if device_ids is None:
        return list(jax.devices())
    if len(device_ids) == 0:
        raise ValueError("devices must be non-empty when specified.")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError(f"Duplicate device indices in devices={device_ids}")

    # Restrict CUDA_VISIBLE_DEVICES before XLA initializes so unselected GPUs are untouched.
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    if existing:
        visible = [d.strip() for d in existing.split(",") if d.strip()]
        if all(0 <= i < len(visible) for i in device_ids):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
                visible[i] for i in device_ids
            )
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in device_ids)

    available = list(jax.devices())
    if len(available) == len(device_ids):
        return available
    # Fallback when JAX was already initialized in-process or running on CPU.
    return [available[i] for i in device_ids]


def find_audio_files(root: Path) -> list[Path]:
    """Recursively collect sorted audio files under `root`."""
    if not root.exists():
        raise FileNotFoundError(f"Audio directory not found: {root}")
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def save_autoencoder(
    encoder: Wav2VecVocalEncoder,
    path: Path,
    prefix: str = "encoder.",
) -> None:
    """Save Wav2VecVocalEncoder weights atomically to a safetensors file."""
    state = nnx.state(encoder)
    tensors: dict[str, np.ndarray] = {}

    def collect(kp, leaf):
        tensors[prefix + _path_to_key(kp)] = np.asarray(jax.device_get(leaf))
        return leaf

    jax.tree_util.tree_map_with_path(collect, state)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp))
    tmp.replace(path)


def _get_pitch_detector() -> SwiftF0:
    detector = getattr(_WORKER_LOCAL, "detector", None)
    if detector is None:
        detector = SwiftF0(threads=1, spin=False)
        _WORKER_LOCAL.detector = detector
    return detector


def _read_audio_mono(path: Path, target_sr: int) -> np.ndarray:
    """Load an audio file as mono float32 resampled to `target_sr`."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        g = math.gcd(target_sr, sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    return np.asarray(audio, dtype=np.float32)


def _frame_rms(audio: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """Exact NumPy equivalent of `librosa.feature.rms(y=audio, frame_length=int(0.032*sr))`."""
    frame_length = int(0.032 * sr)
    padded = np.pad(audio, frame_length // 2, mode="constant")
    n_frames = 1 + (len(padded) - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[
        ::hop_length
    ][:n_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=-1, dtype=np.float32))
    return (rms / (float(np.max(rms)) + 1e-8)).astype(np.float32)


def extract_crop_features(
    path: Path,
    *,
    sr: int,
    chunk_samples: int,
    rng_seed: int,
    train: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load, normalize, and crop an audio file, then extract (audio, f0, rms, glottis_opening)."""
    audio = _read_audio_mono(path, sr)
    if len(audio) == 0:
        audio = np.zeros(chunk_samples, dtype=np.float32)
    else:
        audio = audio - float(np.mean(audio))
        audio = (audio / (float(np.max(np.abs(audio))) + 1e-8)).astype(np.float32)

    n = len(audio)
    if n >= chunk_samples:
        if train:
            rng = np.random.default_rng(rng_seed)
            start = int(rng.integers(0, n - chunk_samples + 1))
        else:
            start = 0
        crop = audio[start : start + chunk_samples]
    else:
        crop = np.pad(audio, (0, chunk_samples - n))

    # Re-normalize peak on the cropped window to match inference conditioning.
    peak = float(np.max(np.abs(crop)))
    if peak > 1e-8:
        crop = (crop / (peak + 1e-8)).astype(np.float32)

    detector = _get_pitch_detector()
    pitch = detector.detect(crop, sr, fmin=50, fmax=500)
    f0 = np.asarray(pitch.pitch_hz, dtype=np.float64)
    confidence = np.clip(np.nan_to_num(pitch.confidence), 0.0, 1.0)
    valid = np.flatnonzero((confidence > 0.9) & (f0 >= 50) & (f0 <= 500))
    f0 = (
        np.interp(np.arange(len(f0)), valid, f0[valid])
        if len(valid)
        else np.full(len(f0), 150.0)
    ).astype(np.float32)
    glottis_in = (1.0 - confidence).astype(np.float32)
    rms = _frame_rms(crop, sr)

    return crop, f0, rms, glottis_in


def _build_batch(
    paths: list[Path],
    indices: np.ndarray,
    *,
    sr: int,
    chunk_samples: int,
    base_seed: int,
    train: bool,
    pool: ThreadPoolExecutor | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if pool is None:
        items = [
            extract_crop_features(
                paths[int(idx)],
                sr=sr,
                chunk_samples=chunk_samples,
                rng_seed=base_seed + k,
                train=train,
            )
            for k, idx in enumerate(indices)
        ]
    else:
        futures = [
            pool.submit(
                extract_crop_features,
                paths[int(idx)],
                sr=sr,
                chunk_samples=chunk_samples,
                rng_seed=base_seed + k,
                train=train,
            )
            for k, idx in enumerate(indices)
        ]
        items = [f.result() for f in futures]

    xs, f0s, rmss, glots = zip(*items)
    return (
        np.stack(xs, axis=0),
        np.stack(f0s, axis=0),
        np.stack(rmss, axis=0),
        np.stack(glots, axis=0),
    )


def train_autoencoder(opt: TrainOptions | None = None) -> Path:
    """Run autoencoder training/fine-tuning and return the output directory."""
    if opt is None:
        raise ValueError("TrainOptions with --train-dir must be provided.")

    if opt.jax_cache_dir is not None:
        jax.config.update("jax_compilation_cache_dir", str(opt.jax_cache_dir))

    devices = select_devices(opt.devices)
    n_devices = len(devices)
    if opt.batch_size % n_devices != 0:
        raise ValueError(
            f"batch_size ({opt.batch_size}) must be divisible by number of devices ({n_devices})."
        )

    mesh = Mesh(np.array(devices), ("data",))
    rep_sharding = NamedSharding(mesh, PartitionSpec())
    data_sharding = NamedSharding(mesh, PartitionSpec("data"))

    opt.output.mkdir(parents=True, exist_ok=True)

    train_files = find_audio_files(opt.train_dir)
    if not train_files:
        raise ValueError(f"No audio files found under train_dir={opt.train_dir}")

    val_files: list[Path] = []
    if opt.val_dir is not None:
        val_files = find_audio_files(opt.val_dir)
        if not val_files:
            raise ValueError(f"No audio files found under val_dir={opt.val_dir}")
        if opt.max_val_clips > 0 and len(val_files) > opt.max_val_clips:
            idxs = np.linspace(0, len(val_files) - 1, opt.max_val_clips, dtype=int)
            val_files = [val_files[i] for i in idxs]

    print(
        f"Devices ({n_devices}): {devices} | train={len(train_files)} val={len(val_files)} | "
        f"batch={opt.batch_size} ({opt.batch_size // n_devices}/device)",
        flush=True,
    )

    sim = TransmissionLineSimulator(
        SimulatorOptions(
            SR=opt.SR,
            TF=opt.chunk_seconds,
            N=32,
            win_size=0.025,
            fft_size=1024,
        )
    )
    chunk_samples = sim.NF

    init_ckpt_path: Path | None = None
    if opt.from_pretrained is not None:
        if opt.from_pretrained in get_args(Language):
            init_ckpt_path = resolve_checkpoint(None, language=opt.from_pretrained)
        else:
            init_ckpt_path = Path(opt.from_pretrained)
            if not init_ckpt_path.is_file():
                raise FileNotFoundError(f"Pretrained checkpoint not found: {init_ckpt_path}")

    if init_ckpt_path is not None:
        print(f"Initializing encoder from {init_ckpt_path}...", flush=True)
        encoder = load_autoencoder(
            init_ckpt_path, n_windows=sim.n_windows, n_sections=sim.N
        )
    else:
        print("Initializing encoder from scratch...", flush=True)
        encoder = Wav2VecVocalEncoder(
            in_channels=1,
            n_windows=sim.n_windows,
            N=2,
            x_coords=sim.N - 1,
            n_levels=5,
            rngs=nnx.Rngs(opt.seed),
        )

    mrstft = MultiResolutionSTFTLoss(
        fft_sizes=[2048, 1024, 512],
        hop_sizes=[160, 80, 40],
        win_lengths=[800, 400, 160],
        w_sc=0.0,
        w_log_mag=1.0,
        scale="mel",
        n_bins=128,
        sample_rate=opt.SR,
        scale_invariance=True,
    )

    schedule = optax.schedules.warmup_constant_schedule(
        init_value=1e-6,
        peak_value=opt.learning_rate,
        warmup_steps=opt.warmup_steps,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(opt.grad_clip),
        optax.adamw(learning_rate=schedule, weight_decay=opt.weight_decay),
    )

    # Replicate encoder and optimizer state across the mesh (avoids step-2 recompilation).
    nnx.update(
        encoder,
        jax.tree.map(
            lambda a: jax.device_put(np.asarray(a), rep_sharding), nnx.state(encoder)
        ),
    )
    optimizer = nnx.Optimizer(encoder, tx, wrt=nnx.Param)
    nnx.update(optimizer, jax.device_put(nnx.state(optimizer), rep_sharding))

    tract_length = jnp.asarray(TRACT_LENGTH_CM, dtype=jnp.float32)
    t_dst = jnp.linspace(0.0, 1.0, chunk_samples)

    def loss_fn(model: Wav2VecVocalEncoder, x, f0, rms, glot_in, keys):
        def synth_one(f, r, g, k):
            pulse_key, noise_key, sim_key = jax.random.split(k, 3)
            uin = lf_pulse(f, r, g, key=pulse_key, sr=opt.SR, nf=chunk_samples)
            return uin, noise_key, sim_key

        uin, noise_keys, sim_keys = jax.vmap(synth_one)(f0, rms, glot_in, keys)
        uin = jax.lax.stop_gradient(uin)

        areas, glottis_opening, _, rms_pred, _, _ = model(x)
        g_up = jax.vmap(jnp.interp, in_axes=(None, None, 0))(
            t_dst, jnp.linspace(0.0, 1.0, glottis_opening.shape[-1]), glottis_opening
        )
        r_up = jax.vmap(jnp.interp, in_axes=(None, None, 0))(
            t_dst, jnp.linspace(0.0, 1.0, rms_pred.shape[-1]), rms_pred
        )

        def rollout_one(u, a, g, r, nk, sk):
            u_mod = r * u + jax.random.normal(nk, u.shape) * g
            return sim.rollout(u_mod, a, tract_length, sk)

        y = jax.vmap(rollout_one)(uin, areas, g_up, r_up, noise_keys, sim_keys)
        y = y / (jnp.max(jnp.abs(y), axis=1, keepdims=True) + 1e-8)
        return mrstft(x, y)

    grad_fn = nnx.value_and_grad(loss_fn)
    p_rep = PartitionSpec()
    p_data = PartitionSpec("data")

    @nnx.shard_map(
        mesh=mesh,
        in_specs=(p_rep, p_data, p_data, p_data, p_data, p_data),
        out_specs=(p_rep, p_rep),
    )
    def grad_and_reduce(model, x, f0, rms, glot, keys):
        loss, grads = grad_fn(model, x, f0, rms, glot, keys)
        return jax.lax.pmean(loss, "data"), jax.lax.pmean(grads, "data")

    @nnx.jit
    def train_step(model, optimizer, x, f0, rms, glot, keys):
        loss, grads = grad_and_reduce(model, x, f0, rms, glot, keys)
        optimizer.update(model, grads)
        return loss

    @nnx.shard_map(
        mesh=mesh,
        in_specs=(p_rep, p_data, p_data, p_data, p_data, p_data),
        out_specs=p_rep,
    )
    def eval_sharded(model, x, f0, rms, glot, keys):
        return jax.lax.pmean(loss_fn(model, x, f0, rms, glot, keys), "data")

    @nnx.jit
    def eval_step(model, x, f0, rms, glot, keys):
        return eval_sharded(model, x, f0, rms, glot, keys)

    config = {
        k: str(v.resolve())
        if isinstance(v, Path)
        else (list(v) if isinstance(v, tuple) else v)
        for k, v in asdict(opt).items()
    }
    config.update(
        resolved_init_checkpoint=str(init_ckpt_path.resolve())
        if init_ckpt_path
        else None,
        n_devices=n_devices,
        n_train_files=len(train_files),
        n_val_files=len(val_files),
        tract_length_cm=TRACT_LENGTH_CM,
    )
    (opt.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    worker_pool = (
        ThreadPoolExecutor(max_workers=opt.num_workers) if opt.num_workers > 0 else None
    )
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    try:
        val_batches = None
        if val_files:
            n_val = (len(val_files) // opt.batch_size) * opt.batch_size
            val_idxs = (
                np.resize(np.arange(len(val_files)), opt.batch_size)
                if n_val == 0
                else np.arange(n_val)
            )
            vx, vf0, vrms, vglot = _build_batch(
                val_files,
                val_idxs,
                sr=opt.SR,
                chunk_samples=chunk_samples,
                base_seed=999000,
                train=False,
                pool=worker_pool,
            )
            n_vb = len(val_idxs) // opt.batch_size
            val_batches = (
                vx.reshape(n_vb, opt.batch_size, -1),
                vf0.reshape(n_vb, opt.batch_size, -1),
                vrms.reshape(n_vb, opt.batch_size, -1),
                vglot.reshape(n_vb, opt.batch_size, -1),
            )

        def run_eval() -> float:
            assert val_batches is not None
            vx, vf0, vrms, vglot = val_batches
            losses = []
            for k in range(vx.shape[0]):
                eval_keys = jax.random.split(jax.random.key(10000 + k), opt.batch_size)
                loss = eval_step(
                    encoder,
                    jax.device_put(vx[k], data_sharding),
                    jax.device_put(vf0[k], data_sharding),
                    jax.device_put(vrms[k], data_sharding),
                    jax.device_put(vglot[k], data_sharding),
                    jax.device_put(eval_keys, data_sharding),
                )
                losses.append(float(loss))
            return float(np.mean(losses))

        with jax.set_mesh(mesh):
            best_val = math.inf
            if val_batches is not None:
                t0 = perf_counter()
                best_val = run_eval()
                print(
                    f"step=   0 | init_val_loss={best_val:.4f} "
                    f"(compiled eval in {perf_counter() - t0:.1f}s)",
                    flush=True,
                )

            rng = np.random.default_rng(opt.seed)
            order = rng.permutation(len(train_files))
            ptr = 0

            def next_batch(step_num: int):
                nonlocal order, ptr
                idxs: list[int] = []
                while len(idxs) < opt.batch_size:
                    if ptr >= len(order):
                        order = rng.permutation(len(train_files))
                        ptr = 0
                    take = min(opt.batch_size - len(idxs), len(order) - ptr)
                    idxs.extend(order[ptr : ptr + take].tolist())
                    ptr += take
                return _build_batch(
                    train_files,
                    np.asarray(idxs, dtype=np.int64),
                    sr=opt.SR,
                    chunk_samples=chunk_samples,
                    base_seed=step_num * 1000 + opt.seed,
                    train=True,
                    pool=worker_pool,
                )

            next_fut = prefetch_pool.submit(next_batch, 1)
            log_path = opt.output / "train_log.jsonl"
            t_start = perf_counter()
            ema_loss: float | None = None

            for step in range(1, opt.steps + 1):
                xb, f0b, rmsb, glotb = next_fut.result()
                if step < opt.steps:
                    next_fut = prefetch_pool.submit(next_batch, step + 1)

                step_keys = jax.random.split(
                    jax.random.key(opt.seed + step), opt.batch_size
                )

                t_s = perf_counter()
                loss = train_step(
                    encoder,
                    optimizer,
                    jax.device_put(xb, data_sharding),
                    jax.device_put(f0b, data_sharding),
                    jax.device_put(rmsb, data_sharding),
                    jax.device_put(glotb, data_sharding),
                    jax.device_put(step_keys, data_sharding),
                )
                loss_val = float(loss)
                dt = perf_counter() - t_s
                ema_loss = (
                    loss_val if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_val
                )

                if step == 1 or step % opt.log_every == 0 or step == opt.steps:
                    elapsed = (perf_counter() - t_start) / 60.0
                    print(
                        f"step={step:5d}/{opt.steps} | loss={loss_val:.4f} "
                        f"(ema={ema_loss:.4f}) | {dt:.2f}s/step | elapsed={elapsed:.1f}m",
                        flush=True,
                    )

                if step % opt.eval_every == 0 or step == opt.steps:
                    rec: dict[str, float | int] = {
                        "step": step,
                        "train_loss": loss_val,
                        "ema_loss": ema_loss,
                    }
                    if val_batches is not None:
                        val_loss = run_eval()
                        is_best = val_loss < best_val
                        if is_best:
                            best_val = val_loss
                            save_autoencoder(encoder, opt.output / "best.safetensors")
                        rec["val_loss"] = val_loss
                        rec["best_val"] = best_val
                        print(
                            f"*** EVAL step={step:5d} | val_loss={val_loss:.4f} "
                            f"(best={best_val:.4f}{' NEW BEST' if is_best else ''}) ***",
                            flush=True,
                        )

                    save_autoencoder(
                        encoder, opt.output / f"step_{step:05d}.safetensors"
                    )
                    save_autoencoder(encoder, opt.output / "latest.safetensors")
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
    finally:
        if worker_pool is not None:
            worker_pool.shutdown()
        prefetch_pool.shutdown()

    if val_batches is not None:
        print(
            f"Finished {opt.steps} steps. Best val={best_val:.4f}. Saved to {opt.output}",
            flush=True,
        )
    else:
        print(f"Finished {opt.steps} steps. Saved to {opt.output}", flush=True)
    return opt.output


if __name__ == "__main__":
    train_autoencoder(tyro.cli(TrainOptions))
