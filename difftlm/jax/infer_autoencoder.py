"""Reconstruct an utterance with a pretrained Wav2VecVocalEncoder checkpoint.

Run from the repository directory:

    uv run python -m difftlm.jax.infer_autoencoder --path assets/jude.wav
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

from flax import nnx
from huggingface_hub import hf_hub_download
import jax
import jax.numpy as jnp
import librosa
import numpy as np
from safetensors import safe_open
import soundfile as sf
from swift_f0 import SwiftF0
import tyro

from .glottis import lf_pulse
from .tract import SimulatorOptions, TransmissionLineSimulator
from .wav2vec import Wav2VecVocalEncoder
from ..viz import save_tract_visualizations


TRACT_LENGTH_CM = 15.5

Language = Literal[
    "english",
    "german",
    "dutch",
    "french",
    "spanish",
    "italian",
    "portuguese",
    "polish",
    "korean",
    "japanese",
    "chinese",
]


def default_checkpoint(language: str = "english") -> Path:
    return Path(__file__).resolve().parents[2] / "weights" / f"difftlm-{language}.safetensors"


def resolve_checkpoint(
    checkpoint: str | Path | None = None,
    *,
    language: str = "english",
    repo_id: str = "emc348/difftlm",
    filename: str | None = None,
) -> Path:
    """Return a local checkpoint path, downloading from Hugging Face Hub if omitted and not cached locally."""
    if checkpoint is not None:
        return Path(checkpoint)
    if filename is None:
        filename = f"difftlm-{language}.safetensors"
    local = Path(__file__).resolve().parents[2] / "weights" / filename
    if local.is_file():
        return local
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


@dataclass
class InferOptions:
    """Reconstruct speech and vocal-tract geometry with the pretrained autoencoder."""

    path: Path = Path(__file__).resolve().parents[2] / "assets/jude.wav"
    """Input speech audio file."""
    language: Language = "english"
    """Language checkpoint to load from Hugging Face (`emc348/difftlm`) when `--checkpoint` is omitted."""
    checkpoint: Path | None = None
    """Path to a local .safetensors checkpoint (downloads from Hugging Face if omitted)."""
    output: Path = Path(__file__).resolve().parents[2] / "outputs/autoencoder"
    """Output directory."""
    duration: float | None = None
    """Optionally use only the first `duration` seconds."""
    SR: int = 16000
    """Sample rate (Hz); must match the checkpoint (16000 for LibriTTS-R)."""
    chunk_seconds: float = 3.0
    """Chunk duration (s) matching the checkpoint's training window."""
    seed: int = 0
    """PRNG seed for glottal aspiration and turbulence noise."""
    save_viz: bool = True
    """Save tube_geometry.mp4 visualization."""


def _path_to_key(path) -> str:
    parts = []
    for entry in path:
        if hasattr(entry, "key"):
            parts.append(str(entry.key))
        elif hasattr(entry, "name"):
            parts.append(str(entry.name))
        elif hasattr(entry, "idx"):
            parts.append(str(entry.idx))
        else:
            parts.append(str(entry))
    if parts and parts[-1] == "value":
        parts = parts[:-1]
    return ".".join(parts)


def load_autoencoder(
    checkpoint: str | Path | None = None,
    n_windows: int = 477,
    *,
    n_sections: int = 32,
    N: int = 2,
    n_levels: int = 5,
    prefix: str = "encoder.",
    language: str = "english",
    repo_id: str = "emc348/difftlm",
    filename: str | None = None,
) -> Wav2VecVocalEncoder:
    """Load Wav2VecVocalEncoder weights from a Flax safetensors checkpoint."""
    checkpoint_path = resolve_checkpoint(
        checkpoint, language=language, repo_id=repo_id, filename=filename
    )
    encoder = Wav2VecVocalEncoder(
        in_channels=1,
        n_windows=n_windows,
        N=N,
        x_coords=n_sections - 1,
        n_levels=n_levels,
        rngs=nnx.Rngs(0),
    )
    graph_def, state = nnx.split(encoder)

    with safe_open(checkpoint_path, framework="numpy") as stream:
        tensors = {
            k[len(prefix) :]: stream.get_tensor(k)
            for k in stream.keys()
            if k.startswith(prefix)
        }

    used_keys = set()

    def load_leaf(path, leaf):
        key = _path_to_key(path)
        if key not in tensors:
            raise KeyError(f"Missing checkpoint tensor for state path {key!r}")
        arr = jnp.asarray(tensors[key])
        if arr.shape != leaf.shape:
            raise ValueError(
                f"Shape mismatch for {key!r}: checkpoint {arr.shape} vs model {leaf.shape}"
            )
        used_keys.add(key)
        return arr.astype(leaf.dtype)

    loaded_state = jax.tree_util.tree_map_with_path(load_leaf, state)
    unused = sorted(set(tensors) - used_keys)
    if unused:
        raise ValueError(f"Unexpected encoder tensors in checkpoint: {unused}")

    return nnx.merge(graph_def, loaded_state)


def estimate_excitation(audio: np.ndarray, sr: int, key: jax.Array):
    """Estimate pitch, voicing, and RMS, then synthesize the base LF glottal pulse."""
    pitch = SwiftF0(threads=1).detect(audio, sr, fmin=50, fmax=500)
    f0 = np.asarray(pitch.pitch_hz, dtype=np.float64)
    confidence = np.clip(np.nan_to_num(pitch.confidence), 0.0, 1.0)
    valid = np.flatnonzero((confidence > 0.9) & (f0 >= 50) & (f0 <= 500))
    f0 = (
        np.interp(np.arange(len(f0)), valid, f0[valid])
        if len(valid)
        else np.full(len(f0), 150.0)
    )
    rms = librosa.feature.rms(y=audio, frame_length=int(0.032 * sr))[0]
    rms = rms / (np.max(rms) + 1e-8)

    uin = lf_pulse(
        jnp.asarray(f0, dtype=jnp.float32),
        jnp.asarray(rms, dtype=jnp.float32),
        jnp.asarray(1.0 - confidence, dtype=jnp.float32),
        key=key,
        sr=sr,
        nf=len(audio),
    )
    return np.asarray(uin, dtype=np.float32), f0, rms, confidence


def reconstruct_utterance(opt: InferOptions | None = None):
    opt = InferOptions() if opt is None else opt

    audio, _ = librosa.load(opt.path, sr=opt.SR, mono=True, duration=opt.duration)
    audio = audio - np.mean(audio)
    audio = (audio / (np.max(np.abs(audio)) + 1e-8)).astype(np.float32)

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

    checkpoint_path = resolve_checkpoint(opt.checkpoint, language=opt.language)
    print(f"Loading autoencoder from {checkpoint_path}...", flush=True)
    encoder = load_autoencoder(
        checkpoint_path, n_windows=sim.n_windows, n_sections=sim.N, language=opt.language
    )

    key = jax.random.key(opt.seed)
    key, pulse_key = jax.random.split(key)
    print(f"Estimating glottal excitation ({len(audio) / opt.SR:.2f}s)...", flush=True)
    t0 = perf_counter()
    uin_base, f0, rms_in, confidence = estimate_excitation(audio, opt.SR, pulse_key)
    print(f"Excitation estimated in {perf_counter() - t0:.2f}s.", flush=True)

    @nnx.jit
    def infer_chunk(model, x_chunk, uin_chunk, chunk_key):
        noise_key, sim_key = jax.random.split(chunk_key)
        # Pretrained checkpoints were trained with a fixed 15.5 cm tract length.
        areas, glottis_opening, _, rms_pred, s0, _ = model(x_chunk[None, :])
        areas = areas[0]
        tract_length = jnp.asarray(TRACT_LENGTH_CM, dtype=areas.dtype)
        s0 = s0[0, 0]

        glottis_up = jnp.interp(
            jnp.linspace(0.0, 1.0, chunk_samples),
            jnp.linspace(0.0, 1.0, glottis_opening.shape[-1]),
            glottis_opening[0],
        )
        rms_up = jnp.interp(
            jnp.linspace(0.0, 1.0, chunk_samples),
            jnp.linspace(0.0, 1.0, rms_pred.shape[-1]),
            rms_pred[0],
        )
        noise = jax.random.normal(noise_key, uin_chunk.shape)
        uin_mod = rms_up * uin_chunk + noise * glottis_up
        y_chunk = sim.rollout(uin_mod, areas, L=tract_length, key=sim_key)
        return y_chunk, uin_mod, areas, glottis_up, rms_up, s0, tract_length

    n_chunks = math.ceil(len(audio) / chunk_samples)
    reconstructed = np.zeros(len(audio), dtype=np.float32)
    uin_all = np.zeros(len(audio), dtype=np.float32)
    glottis_all = np.zeros(len(audio), dtype=np.float32)
    rms_all = np.zeros(len(audio), dtype=np.float32)
    area_chunks = []
    tract_lengths = []
    s0_values = []

    t0 = perf_counter()
    for i in range(n_chunks):
        start = i * chunk_samples
        end = min(start + chunk_samples, len(audio))
        valid_len = end - start

        x_chunk = audio[start:end]
        uin_chunk = uin_base[start:end]
        if valid_len < chunk_samples:
            pad = chunk_samples - valid_len
            x_chunk = np.pad(x_chunk, (0, pad))
            uin_chunk = np.pad(uin_chunk, (0, pad))

        key, chunk_key = jax.random.split(key)
        y_chunk, uin_mod, areas, glottis_up, rms_up, s0, tract_length = infer_chunk(
            encoder, jnp.asarray(x_chunk), jnp.asarray(uin_chunk), chunk_key
        )
        reconstructed[start:end] = np.asarray(y_chunk[:valid_len])
        uin_all[start:end] = np.asarray(uin_mod[:valid_len])
        glottis_all[start:end] = np.asarray(glottis_up[:valid_len])
        rms_all[start:end] = np.asarray(rms_up[:valid_len])

        valid_windows = max(1, (valid_len - sim.frame_length) // sim.hop_length + 1)
        area_chunks.append(np.asarray(areas[:valid_windows]))
        tract_lengths.append(float(tract_length))
        s0_values.append(float(s0))

    print(f"Reconstructed {n_chunks} chunk(s) in {perf_counter() - t0:.2f}s.", flush=True)

    all_areas = np.concatenate(area_chunks, axis=0)
    mean_length = float(np.mean(tract_lengths))
    peak = float(np.max(np.abs(reconstructed)))
    reconstructed_norm = reconstructed / (peak + 1e-8)

    opt.output.mkdir(parents=True, exist_ok=True)
    sf.write(opt.output / "target.wav", audio, opt.SR, subtype="FLOAT")
    sf.write(opt.output / "uin.wav", uin_all, opt.SR, subtype="FLOAT")
    sf.write(opt.output / "reconstructed.wav", reconstructed_norm, opt.SR)
    np.savez(
        opt.output / "reconstruction.npz",
        areas=all_areas,
        glottis_opening=glottis_all,
        rms=rms_all,
        s0=np.asarray(s0_values, dtype=np.float32),
        tract_length=np.asarray(tract_lengths, dtype=np.float32),
        f0=f0,
        rms_in=rms_in,
        confidence=confidence,
        uin=uin_all,
        reconstructed=reconstructed,
        target=audio,
        sample_rate=opt.SR,
    )
    config = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in asdict(opt).items()
    }
    config.update(
        checkpoint=str(checkpoint_path.resolve()),
        duration_actual=len(audio) / opt.SR,
        n_chunks=n_chunks,
        tract_length_cm=mean_length,
        s0_mean=float(np.mean(s0_values)),
    )
    (opt.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    if opt.save_viz:
        save_tract_visualizations(
            all_areas,
            opt.output,
            audio_path=opt.output / "reconstructed.wav",
            target_audio=audio,
            reconstructed_audio=reconstructed_norm,
            length_cm=mean_length,
            hop_seconds=sim.hop_length / sim.SR,
            window_seconds=sim.frame_length / sim.SR,
            save_png=False,
        )

    print(
        f"Saved reconstruction to {opt.output} "
        f"(L={mean_length:.2f} cm, s0={np.mean(s0_values):.2f})"
    )
    return reconstructed_norm, all_areas, mean_length


if __name__ == "__main__":
    reconstruct_utterance(tyro.cli(InferOptions))
