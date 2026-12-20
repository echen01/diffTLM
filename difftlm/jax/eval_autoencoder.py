"""Evaluate autoencoder speech intelligibility (WER and CER with 95% CIs) using Whisper.

Run end-to-end (synthesize with a checkpoint, then score with Whisper):

    uv run python -m difftlm.jax.eval_autoencoder \
        --audio-dir /path/to/test_audio \
        --transcripts /path/to/transcripts.txt \
        --language english \
        --checkpoint weights/difftlm-english.safetensors \
        --output outputs/eval_english

Or score already-reconstructed WAVs directly:

    uv run python -m difftlm.jax.eval_autoencoder \
        --reconstructed-dir outputs/eval_english/reconstructed \
        --transcripts /path/to/transcripts.txt \
        --language english
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import re
from time import perf_counter

from flax import nnx
import jax
import jax.numpy as jnp
import jiwer
import numpy as np
from opencc import OpenCC
import soundfile as sf
from swift_f0 import SwiftF0
import torch
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import tyro

from .glottis import lf_pulse
from .infer_autoencoder import (
    TRACT_LENGTH_CM,
    load_autoencoder,
    resolve_checkpoint,
)
from .tract import SimulatorOptions, TransmissionLineSimulator
from .train_autoencoder import _frame_rms, _read_audio_mono, find_audio_files

_CJK_RE = re.compile(r"[^\u4e00-\u9fff]")


@dataclass
class EvalOptions:
    """Synthesize utterances (optional) and evaluate WER / CER with Whisper."""

    audio_dir: Path | None = None
    """Directory of input ground-truth audio files (searched recursively)."""
    reconstructed_dir: Path | None = None
    """Directory of already-reconstructed audio files; if set, skips autoencoder synthesis."""
    transcripts: Path | None = None
    """Ground-truth transcripts: a JSON/text/TSV file or a directory of per-clip .txt/.normalized.txt files.
    If omitted, Whisper transcriptions of `audio_dir` are used as pseudo-references."""
    language: str = "english"
    """Whisper language name (e.g. english, german, spanish, french, korean, japanese, chinese)."""
    checkpoint: Path | None = None
    """Local .safetensors checkpoint (downloads `difftlm-<language>.safetensors` from HF Hub if omitted)."""
    output: Path = Path("outputs/eval_autoencoder")
    """Output directory for metrics.json, predictions.jsonl, and reconstructed audio."""
    eval_ground_truth: bool = False
    """Also compute Whisper WER / CER on `audio_dir` against `transcripts`."""
    whisper_model: str = "openai/whisper-large-v3-turbo"
    """Hugging Face Whisper model identifier."""
    num_beams: int = 5
    """Beam width for Whisper decoding (5 matches the paper; use 1 for greedy decoding)."""
    batch_size: int = 16
    """Chunk batch size for JAX autoencoder synthesis (Whisper always decodes at batch size 1)."""
    max_clips: int | None = None
    """Optional limit on the number of clips evaluated."""
    SR: int = 16000
    """Sample rate (Hz)."""
    chunk_seconds: float = 3.0
    """Chunk duration (s) matching the checkpoint's training window."""
    seed: int = 0
    """PRNG seed for glottal excitation and tract turbulence."""
    device: str = "cuda"
    """PyTorch device for Whisper ('cuda' or 'cpu'; falls back to 'cpu' if CUDA is unavailable)."""
    save_audio: bool = True
    """Save reconstructed WAV files to `output/reconstructed` when synthesizing."""


def normalize_text(language: str, text: str, cc=None) -> str:
    """Normalize text for WER/CER scoring (Traditional->Simplified CJK extraction for Chinese)."""
    if language.lower() == "chinese":
        if cc is not None:
            text = cc.convert(text)
        return _CJK_RE.sub("", text)
    return text.strip()


def load_transcripts(path: Path, language: str, cc=None) -> dict[str, str]:
    """Load stem -> transcript mappings from a JSON file, delimited text file, or directory of .txt files."""
    if not path.exists():
        raise FileNotFoundError(f"Transcripts path not found: {path}")

    out: dict[str, str] = {}
    if path.is_dir():
        # Prefer LibriTTS-R *.normalized.txt when present, otherwise fall back to *.txt.
        txt_files = sorted(path.rglob("*.normalized.txt"))
        if not txt_files:
            txt_files = sorted(path.rglob("*.txt"))
        for f in txt_files:
            stem = f.name[:-len(".normalized.txt")] if f.name.endswith(".normalized.txt") else f.stem
            out[stem] = normalize_text(language, f.read_text(encoding="utf-8"), cc)
        return out

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                out[Path(str(k)).stem] = normalize_text(language, str(v), cc)
        elif isinstance(data, list):
            for row in data:
                key = row.get("stem") or row.get("id") or row.get("audio_path") or row.get("path")
                txt = row.get("text") or row.get("transcript") or ""
                if key:
                    out[Path(str(key)).stem] = normalize_text(language, str(txt), cc)
        return out

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if "|" in line and "\t" not in line:
            parts = line.split("|")
            if len(parts) >= 2:
                key = Path(parts[0].strip()).stem
                out[key] = normalize_text(language, parts[1], cc)
                continue
        parts = line.split("\t", 1) if "\t" in line else line.split(None, 1)
        if len(parts) == 2:
            key = Path(parts[0].strip()).stem
            out[key] = normalize_text(language, parts[1], cc)
    return out


def _ratio_ci(errors: np.ndarray, lengths: np.ndarray) -> tuple[float, float]:
    """Delta-method 95% confidence interval for corpus-level ratio sum(errors) / sum(lengths)."""
    total = float(lengths.sum())
    rate = float(errors.sum() / total) if total > 0 else 0.0
    m = len(errors)
    if m > 1 and total > 0:
        var = (m / (total**2)) * float(np.sum((errors - rate * lengths) ** 2)) / (m - 1)
        ci = float(1.96 * math.sqrt(max(var, 0.0)))
    else:
        ci = 0.0
    return rate, ci


def compute_metrics(
    language: str,
    references: list[str],
    hypotheses: list[str],
) -> dict[str, float | int | None]:
    """Compute corpus-level WER and CER with 95% confidence intervals (WER omitted for Chinese/Japanese)."""
    cer_transforms = jiwer.Compose(
        [jiwer.RemovePunctuation(), jiwer.Strip(), jiwer.ReduceToListOfListOfChars()]
    )
    wer_transforms = jiwer.Compose(
        [
            jiwer.ToLowerCase(),
            jiwer.ExpandCommonEnglishContractions(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(),
            jiwer.Strip(),
            jiwer.ReduceToListOfListOfWords(),
        ]
    )

    cer_errs, char_lens = [], []
    for ref, hyp in zip(references, hypotheses):
        ref_chars = cer_transforms(ref)[0]
        if not ref_chars:
            continue
        err = jiwer.cer(
            ref,
            hyp,
            reference_transform=cer_transforms,
            hypothesis_transform=cer_transforms,
        )
        cer_errs.append(err * len(ref_chars))
        char_lens.append(len(ref_chars))
    cer, cer_ci = _ratio_ci(np.asarray(cer_errs), np.asarray(char_lens))

    if language.lower() in ("chinese", "japanese"):
        return {
            "n_clips": len(references),
            "wer_pct": None,
            "wer_ci_pct": None,
            "cer_pct": round(100.0 * cer, 2),
            "cer_ci_pct": round(100.0 * cer_ci, 2),
        }

    wer_errs, word_lens = [], []
    for ref, hyp in zip(references, hypotheses):
        ref_words = wer_transforms(ref)[0]
        if not ref_words:
            continue
        err = jiwer.wer(
            ref,
            hyp,
            reference_transform=wer_transforms,
            hypothesis_transform=wer_transforms,
        )
        wer_errs.append(err * len(ref_words))
        word_lens.append(len(ref_words))
    wer, wer_ci = _ratio_ci(np.asarray(wer_errs), np.asarray(word_lens))

    return {
        "n_clips": len(references),
        "wer_pct": round(100.0 * wer, 2),
        "wer_ci_pct": round(100.0 * wer_ci, 2),
        "cer_pct": round(100.0 * cer, 2),
        "cer_ci_pct": round(100.0 * cer_ci, 2),
    }


def synthesize_dataset(
    audio_paths: list[Path],
    *,
    checkpoint: Path | None,
    language: str,
    sr: int,
    chunk_seconds: float,
    batch_size: int,
    seed: int,
    save_dir: Path | None,
) -> dict[str, np.ndarray]:
    """Reconstruct all audio files with the JAX autoencoder in batched 3-second chunks."""
    sim = TransmissionLineSimulator(
        SimulatorOptions(SR=sr, TF=chunk_seconds, N=32, win_size=0.025, fft_size=1024)
    )
    chunk_samples = sim.NF
    fixed_L = jnp.asarray(TRACT_LENGTH_CM, dtype=jnp.float32)
    t_dst = jnp.linspace(0.0, 1.0, chunk_samples)

    checkpoint_path = resolve_checkpoint(checkpoint, language=language)
    print(f"Loading autoencoder from {checkpoint_path}...", flush=True)
    encoder = load_autoencoder(
        checkpoint_path, n_windows=sim.n_windows, n_sections=sim.N, language=language
    )

    @nnx.jit
    def infer_batch(model, x_b, u_b, keys_b):
        areas, glottis_opening, _, rms_pred, _, _ = model(x_b)
        g_up = jax.vmap(jnp.interp, in_axes=(None, None, 0))(
            t_dst, jnp.linspace(0.0, 1.0, glottis_opening.shape[-1]), glottis_opening
        )
        r_up = jax.vmap(jnp.interp, in_axes=(None, None, 0))(
            t_dst, jnp.linspace(0.0, 1.0, rms_pred.shape[-1]), rms_pred
        )

        def rollout_one(u, a, g, r, k):
            noise_key, sim_key = jax.random.split(k)
            u_mod = r * u + jax.random.normal(noise_key, u.shape) * g
            return sim.rollout(u_mod, a, fixed_L, sim_key)

        return jax.vmap(rollout_one)(u_b, areas, g_up, r_up, keys_b)

    t0 = perf_counter()
    detector = SwiftF0(threads=1, spin=False)

    all_x, all_u, all_keys, clip_slices = [], [], [], []
    for p in tqdm(audio_paths, desc="Preparing excitations"):
        audio = _read_audio_mono(p, sr)
        audio = audio - float(np.mean(audio))
        audio = (audio / (float(np.max(np.abs(audio))) + 1e-8)).astype(np.float32)

        pitch = detector.detect(audio, sr, fmin=50, fmax=500)
        f0 = np.asarray(pitch.pitch_hz, dtype=np.float64)
        conf = np.clip(np.nan_to_num(pitch.confidence), 0.0, 1.0)
        valid = np.flatnonzero((conf > 0.9) & (f0 >= 50) & (f0 <= 500))
        f0_interp = (
            np.interp(np.arange(len(f0)), valid, f0[valid])
            if len(valid)
            else np.full(len(f0), 150.0)
        )
        rms = _frame_rms(audio, sr)

        key = jax.random.key(seed)
        key, pulse_key = jax.random.split(key)
        u_base = np.asarray(
            lf_pulse(
                jnp.asarray(f0_interp, dtype=jnp.float32),
                jnp.asarray(rms, dtype=jnp.float32),
                jnp.asarray(1.0 - conf, dtype=jnp.float32),
                key=pulse_key,
                sr=sr,
                nf=len(audio),
            ),
            dtype=np.float32,
        )

        n_chunks = math.ceil(len(audio) / chunk_samples)
        c0 = len(all_x)
        vlens = []
        for i in range(n_chunks):
            s = i * chunk_samples
            e = min(s + chunk_samples, len(audio))
            vl = e - s
            xc, uc = audio[s:e], u_base[s:e]
            if vl < chunk_samples:
                pad = chunk_samples - vl
                xc = np.pad(xc, (0, pad))
                uc = np.pad(uc, (0, pad))
            key, chunk_key = jax.random.split(key)
            all_x.append(xc)
            all_u.append(uc)
            all_keys.append(chunk_key)
            vlens.append(vl)
        clip_slices.append((p.stem, len(audio), c0, vlens))

    X = np.stack(all_x, axis=0)
    U = np.stack(all_u, axis=0)
    K = jnp.stack(all_keys, axis=0)
    n_total = X.shape[0]
    pad_b = (-n_total) % batch_size
    if pad_b:
        zeros = np.zeros((pad_b, chunk_samples), dtype=np.float32)
        X_pad = np.concatenate([X, zeros], axis=0)
        U_pad = np.concatenate([U, zeros], axis=0)
        K_pad = jnp.concatenate([K, jnp.repeat(K[:1], pad_b, axis=0)], axis=0)
    else:
        X_pad, U_pad, K_pad = X, U, K

    out = np.zeros((n_total, chunk_samples), dtype=np.float32)
    for b0 in tqdm(range(0, len(X_pad), batch_size), desc="Synthesizing chunks"):
        b1 = b0 + batch_size
        y_b = infer_batch(
            encoder,
            jnp.asarray(X_pad[b0:b1]),
            jnp.asarray(U_pad[b0:b1]),
            K_pad[b0:b1],
        )
        take = min(batch_size, n_total - b0)
        out[b0 : b0 + take] = np.asarray(y_b[:take])

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    reconstructed: dict[str, np.ndarray] = {}
    for stem, n_samp, c0, vlens in clip_slices:
        rec = np.zeros(n_samp, dtype=np.float32)
        pos = 0
        for k_idx, vl in enumerate(vlens):
            rec[pos : pos + vl] = out[c0 + k_idx, :vl]
            pos += vl
        rec = rec / (float(np.max(np.abs(rec))) + 1e-8)
        reconstructed[stem] = rec
        if save_dir is not None:
            sf.write(save_dir / f"{stem}.wav", rec, sr)

    print(
        f"Synthesized {len(clip_slices)} clips ({n_total} chunks) in {perf_counter() - t0:.1f}s.",
        flush=True,
    )
    del encoder, sim, K, K_pad
    gc.collect()
    return reconstructed


def _load_whisper(model_id: str, device: str):
    use_cuda = device == "cuda" and torch.cuda.is_available()
    torch_device = "cuda" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(torch_device).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor, torch_device, dtype


def transcribe_audio_map(
    audio_map: dict[str, np.ndarray],
    stems: list[str],
    *,
    sr: int,
    language: str,
    model,
    processor,
    torch_device: str,
    dtype,
    num_beams: int,
    cc,
    desc: str = "Transcribing",
) -> list[str]:
    """Transcribe clips one-by-one (bs=1) with Whisper to avoid padding/batch beam drift."""
    hyps: list[str] = []
    for stem in tqdm(stems, desc=desc):
        feats = processor(
            audio_map[stem],
            sampling_rate=sr,
            return_tensors="pt",
            padding="max_length",
            return_attention_mask=True,
        )
        with torch.inference_mode():
            pred_ids = model.generate(
                feats.input_features.to(torch_device, dtype=dtype),
                attention_mask=feats.attention_mask.to(torch_device),
                language=language,
                task="transcribe",
                num_beams=num_beams,
            )
        text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        hyps.append(normalize_text(language, text, cc))
    return hyps


def _format_metrics(label: str, metrics: dict[str, float | int | None]) -> str:
    wer_s = (
        f"{metrics['wer_pct']:5.2f}% ± {metrics['wer_ci_pct']:4.2f}%"
        if metrics["wer_pct"] is not None
        else "  —           "
    )
    return (
        f"[{label:14s}] n={metrics['n_clips']:3d} | "
        f"WER={wer_s} | CER={metrics['cer_pct']:5.2f}% ± {metrics['cer_ci_pct']:4.2f}%"
    )


def evaluate_autoencoder(opt: EvalOptions | None = None) -> dict:
    """Run autoencoder synthesis (unless reconstructed_dir is set) and Whisper WER/CER evaluation."""
    if opt is None:
        raise ValueError("EvalOptions must be provided.")
    if opt.audio_dir is None and opt.reconstructed_dir is None:
        raise ValueError("Provide --audio-dir (to synthesize) and/or --reconstructed-dir (pre-synthesized).")
    if opt.transcripts is None and opt.audio_dir is None:
        raise ValueError("Provide --transcripts or --audio-dir (for Whisper ground-truth references).")

    cc = OpenCC("t2s") if opt.language.lower() == "chinese" else None

    opt.output.mkdir(parents=True, exist_ok=True)

    gt_files: dict[str, Path] = {}
    if opt.audio_dir is not None:
        for p in find_audio_files(opt.audio_dir):
            gt_files[p.stem] = p
        if not gt_files:
            raise ValueError(f"No audio files found under audio_dir={opt.audio_dir}")

    transcript_map: dict[str, str] | None = None
    if opt.transcripts is not None:
        transcript_map = load_transcripts(opt.transcripts, opt.language, cc)
        if not transcript_map:
            raise ValueError(f"No transcripts parsed from {opt.transcripts}")

    # Load or synthesize reconstructed waveforms.
    if opt.reconstructed_dir is not None:
        rec_files = {p.stem: p for p in find_audio_files(opt.reconstructed_dir)}
        if not rec_files:
            raise ValueError(f"No audio files found under reconstructed_dir={opt.reconstructed_dir}")
        stems = sorted(rec_files.keys())
        if transcript_map is not None:
            stems = [s for s in stems if s in transcript_map]
        elif gt_files:
            stems = [s for s in stems if s in gt_files]
        if opt.max_clips is not None:
            stems = stems[: opt.max_clips]
        if not stems:
            raise ValueError("No overlapping stems found between reconstructed_dir and references.")
        reconstructed_audio = {s: _read_audio_mono(rec_files[s], opt.SR) for s in stems}
    else:
        assert opt.audio_dir is not None
        stems = sorted(gt_files.keys())
        if transcript_map is not None:
            stems = [s for s in stems if s in transcript_map]
        if opt.max_clips is not None:
            stems = stems[: opt.max_clips]
        if not stems:
            raise ValueError("No overlapping stems found between audio_dir and transcripts.")
        reconstructed_audio = synthesize_dataset(
            [gt_files[s] for s in stems],
            checkpoint=opt.checkpoint,
            language=opt.language,
            sr=opt.SR,
            chunk_seconds=opt.chunk_seconds,
            batch_size=opt.batch_size,
            seed=opt.seed,
            save_dir=(opt.output / "reconstructed") if opt.save_audio else None,
        )

    t0 = perf_counter()
    whisper_model, processor, torch_device, dtype = _load_whisper(opt.whisper_model, opt.device)
    try:
        rec_hyps = transcribe_audio_map(
            reconstructed_audio,
            stems,
            sr=opt.SR,
            language=opt.language,
            model=whisper_model,
            processor=processor,
            torch_device=torch_device,
            dtype=dtype,
            num_beams=opt.num_beams,
            cc=cc,
            desc=f"Whisper ({opt.language}, rec)",
        )

        gt_hyps: list[str] | None = None
        need_gt_whisper = transcript_map is None or opt.eval_ground_truth
        if need_gt_whisper:
            if not gt_files:
                raise ValueError("--audio-dir is required when --eval-ground-truth is set or --transcripts is omitted.")
            gt_audio = {s: _read_audio_mono(gt_files[s], opt.SR) for s in stems}
            gt_hyps = transcribe_audio_map(
                gt_audio,
                stems,
                sr=opt.SR,
                language=opt.language,
                model=whisper_model,
                processor=processor,
                torch_device=torch_device,
                dtype=dtype,
                num_beams=opt.num_beams,
                cc=cc,
                desc=f"Whisper ({opt.language}, gt)",
            )
    finally:
        del whisper_model
        if torch_device == "cuda":
            torch.cuda.empty_cache()

    if transcript_map is not None:
        refs = [transcript_map[s] for s in stems]
        ref_source = "human_transcripts"
    else:
        assert gt_hyps is not None
        refs = gt_hyps
        ref_source = "whisper_ground_truth"

    rec_metrics = compute_metrics(opt.language, refs, rec_hyps)
    print(_format_metrics("reconstructed", rec_metrics), flush=True)

    gt_metrics = None
    if opt.eval_ground_truth and transcript_map is not None and gt_hyps is not None:
        gt_metrics = compute_metrics(opt.language, refs, gt_hyps)
        print(_format_metrics("ground_truth", gt_metrics), flush=True)

    summary = {
        "language": opt.language,
        "reference_source": ref_source,
        "whisper_model": opt.whisper_model,
        "num_beams": opt.num_beams,
        "checkpoint": str(opt.checkpoint.resolve()) if opt.checkpoint else None,
        "reconstructed": rec_metrics,
        "ground_truth": gt_metrics,
        "eval_seconds": round(perf_counter() - t0, 2),
        "options": {
            k: str(v.resolve()) if isinstance(v, Path) else v
            for k, v in asdict(opt).items()
        },
    }
    (opt.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with open(opt.output / "predictions.jsonl", "w", encoding="utf-8") as f:
        for i, stem in enumerate(stems):
            row = {"stem": stem, "reference": refs[i], "hypothesis": rec_hyps[i]}
            if gt_hyps is not None:
                row["gt_hypothesis"] = gt_hyps[i]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved evaluation results to {opt.output}", flush=True)
    return summary


if __name__ == "__main__":
    evaluate_autoencoder(tyro.cli(EvalOptions))
