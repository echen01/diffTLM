# Reconstructing the Vocal Tract with Differentiable Acoustic Simulation


![image](assets/method.jpg)

**Reconstructing the Vocal Tract with Differentiable Acoustic Simulation** \
Eric Ming Chen, Jin Woo Lee, Vincent Sitzmann \
NeurIPS 2026 Spotlight Paper \
https://arxiv.org/abs/2609.36737 

*The vocal tract is the region of the human body responsible for filtering one's voice to create speech. In this paper, we present a differentiable and GPU accelerated acoustic simulator for the vocal tract. The differentiable simulator synthesizes speech by propagating sound along an acoustic tube model of the vocal tract, and via its gradients, can solve the inverse problem: reconstructing the shape of the vocal tract solely from the sound it produces. Although the inverse mapping between geometry and sound is notoriously non-convex, we discover that gradient descent succeeds with three technical contributions: (1) we design a frequency domain formulation of the vocal tract's fluid dynamics that is 70x more GPU parallelizable than finite differences in time, (2) we integrate a differentiable model for turbulence to synthesize consonants, and (3) similar to prior work in implicit neural representations (INRs) and neural fields, we find that parameterizing the geometry with a neural network accelerates convergence and escapes local minima that trap discrete representations. Because the simulator is differentiable, it is readily integrated with other deep learning pipelines to enable novel linguistics and medical imaging applications. (1) We demonstrate self-supervised autoencoding of vocal tract shapes across 11 languages, and (2) we couple our simulator with a generative model of MRI (magnetic resonance imaging) images to reconstruct one's moving vocal tract from only their speech without paired data.*

### Environment

To sync the environment, run:

```bash
uv sync
```

The simulator is implemented in both JAX (`difftlm.jax`) and PyTorch (`difftlm.torch`).

### Fitting an audio sample (JAX)

To fit `assets/jude.wav` with different neural field representations, run:

```bash
uv run python -m difftlm.jax.fit_sample --network all --output outputs/jude
```

The script first estimates the glottal pulse using SwiftF0, then optimizes the tube geometry to match the target audio. 500 training steps are used by default.

Choose a representation with `--network`:

| Value | Representation |
| --- | --- |
| `cnn` | Convolutional encoder with a multiresolution grid (default) |
| `rff` | MLP with random Fourier features |
| `grid` | A single directly optimized grid |
| `multiscale-grid` | Directly optimized multiresolution grids |
| `mfn` | Multiplicative Fourier filter network |
| `all` | Run all five representations sequentially |

To fit your own recording, or run a shorter experiment:

```bash
uv run python -m difftlm.jax.fit_sample \
    --path /path/to/audio.wav \
    --network rff \
    --duration 2.0 \
    --n-steps 200 \
    --output outputs/custom_rff
```

`--duration` selects the first N seconds; omit it to use the full recording.

### Autoencoding speech to vocal-tract geometry (JAX)

Reconstruct an utterance and predict its vocal-tract area trajectory directly in a single forward pass with the pretrained multilingual autoencoders ([`emc348/difftlm`](https://huggingface.co/emc348/difftlm)):

```bash
uv run python -m difftlm.jax.infer_autoencoder \
    --path assets/jude.wav \
    --language english \
    --output outputs/jude_autoencoder
```

Pretrained checkpoints are available for all 11 languages via `--language` and are downloaded automatically from Hugging Face Hub on first run (`difftlm-<language>.safetensors`). You can also place them in `weights/` or pass a local file with `--checkpoint`.

The script estimates the base glottal excitation with SwiftF0, encodes the audio in 3-second chunks with `Wav2VecVocalEncoder`, and synthesizes the waveform through the JAX vocal-tract simulator.

#### Training or fine-tuning the autoencoder

Train from scratch or fine-tune from a checkpoint (`--from-pretrained <path_or_language>`, accepting a local `.safetensors` path or a language name from `emc348/difftlm`):

```bash
uv run python -m difftlm.jax.train_autoencoder \
    --train-dir /path/to/train_audio \
    --val-dir /path/to/val_audio \
    --from-pretrained weights/difftlm-english.safetensors \
    --devices 0 1 2 3 \
    --batch-size 32 \
    --output outputs/train_autoencoder
```

Audio files are discovered recursively and resampled to 16 kHz automatically. Checkpoints are saved as `.safetensors` (`best.safetensors`, `latest.safetensors`, `step_XXXXX.safetensors`) compatible with `infer_autoencoder`.

#### Evaluating WER and CER
1
Synthesize a test set and evaluate intelligibility (WER/CER with 95% confidence intervals) using `openai/whisper-large-v3-turbo`:

```bash
uv run python -m difftlm.jax.eval_autoencoder \
    --audio-dir /path/to/test_audio \
    --transcripts /path/to/transcripts.txt \
    --language spanish \
    --eval-ground-truth \
    --output outputs/eval_spanish
```

Pass `--checkpoint` for a local `.safetensors` file (otherwise `difftlm-<language>.safetensors` is fetched automatically from Hugging Face Hub), or pass `--reconstructed-dir` to score already-reconstructed WAVs directly. Results are written to `metrics.json` and `predictions.jsonl`.

Evaluation of the released checkpoints in [`emc348/difftlm`](https://huggingface.co/emc348/difftlm) (200 clips per language, `openai/whisper-large-v3-turbo`, `num_beams=5`, batch size 1, 95% confidence intervals) alongside Table 3 of the paper:

| Language | GT WER (%) | Paper WER (%) | Released `diffTLM` WER (%) | GT CER (%) | Paper CER (%) | Released `diffTLM` CER (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | `3.91 ± 0.84` | `5.30 ± 0.94` | `5.56 ± 1.05` | `2.05 ± 0.70` | `2.82 ± 0.75` | `2.83 ± 0.76` |
| German | `5.53 ± 0.78` | `12.49 ± 1.54` | `12.19 ± 1.39` | `2.40 ± 0.47` | `7.89 ± 0.74` | `6.87 ± 0.73` |
| Dutch | `9.24 ± 0.87` | `17.19 ± 1.27` | `16.60 ± 1.38` | `2.59 ± 0.30` | `7.77 ± 0.65` | `6.86 ± 0.66` |
| French | `4.72 ± 0.79` | `12.91 ± 1.38` | `11.96 ± 1.23` | `2.27 ± 0.59` | `7.69 ± 0.85` | `6.84 ± 0.75` |
| Spanish | `3.35 ± 0.69` | `9.27 ± 1.25` | `8.13 ± 1.11` | `1.37 ± 0.44` | `4.43 ± 0.59` | `3.79 ± 0.62` |
| Italian | `9.96 ± 1.18` | `22.01 ± 1.94` | `20.48 ± 2.07` | `2.28 ± 0.32` | `6.98 ± 0.70` | `6.28 ± 0.72` |
| Portuguese | `6.23 ± 0.79` | `23.30 ± 9.33` | `17.94 ± 2.21` | `2.43 ± 0.44` | `12.68 ± 5.90` | `8.95 ± 1.49` |
| Polish | `4.14 ± 0.63` | `12.88 ± 1.08` | `12.27 ± 1.05` | `0.98 ± 0.25` | `4.79 ± 0.42` | `4.30 ± 0.39` |
| Korean | `8.00 ± 2.42` | `19.45 ± 3.49` | `18.14 ± 3.18` | `2.10 ± 0.79` | `6.05 ± 1.25` | `6.11 ± 1.23` |
| Chinese\* | — | — | — | `13.54 ± 3.63` | `30.11 ± 13.00` | `70.24 ± 50.15` |
| Japanese | — | — | — | `6.89 ± 1.19` | `11.88 ± 1.57` | `10.33 ± 1.51` |

\* Under `num_beams=5`, Whisper enters 222–359 character repetition/hallucination loops on 3/200 short AISHELL-3 clips (`SSB00120107`, `SSB12390278`, `SSB18780343`); excluding those 3 looping clips gives `27.10 ± 4.52%` CER (`197/200`), and greedy decoding (`--num-beams 1`, 0 loops) gives `29.71 ± 4.39%` CER (`200/200`). 

### Reconstructing MRI from speech (PyTorch)

Reconstruct a midsagittal MRI video from speech using the pretrained StyleGAN2 checkpoint ([`emc348/usc-span-stylegan2`](https://huggingface.co/emc348/usc-span-stylegan2)):

```bash
uv run python -m difftlm.torch.reconstruct \
    --path assets/jude.wav \
    --subject-id 1 \
    --output outputs/jude_mri
```

The checkpoint (`usc-span-stylegan2.safetensors`) is downloaded automatically from Hugging Face Hub on first run and cached locally. You can also place it at `weights/usc-span-stylegan2.safetensors` or pass a local path with `--checkpoint`.

This initializes from the speaker's mean latent and optimizes temporal StyleGAN latents through the differentiable area extractor and PyTorch vocal tract simulator (400 steps by default). The output folder contains `mri.mp4` (with reconstructed audio), `target.wav`, `reconstructed.wav`, `reconstruction.npz`, and `metadata.json`.

Common options (run with `--help` for all options):

| Flag | Description |
| --- | --- |
| `--subject-id` | Speaker conditioning ID (1–75; inferred from `subNNN` filenames, otherwise 1) |
| `--checkpoint` | Local `.safetensors` checkpoint path (downloads from Hugging Face if omitted) |
| `--start`, `--duration` | Audio interval in seconds (defaults to 3 seconds starting at the detected audio onset) |
| `--n-steps` | Optimization steps (default: 400) |
| `--checkpoint-areas` | Recompute frames during backward to reduce GPU memory (pair with e.g. `--batch-size 8`) |
| `--overlay-areas` | Also save `mri_overlay.mp4` with the extracted airway rays |
| `--device` | `auto` (default), `cuda`, or `cpu` |

For a quick smoke test, add `--duration 0.2 --n-steps 2 --batch-size 4`. GPU runs compile StyleGAN's CUDA kernels on first use (requiring `nvcc`, a C++ compiler, and `ninja`); CPU runs fall back to PyTorch ops.

The bundled StyleGAN code in `difftlm/ext/stylegan/` retains its original [StyleGAN license](difftlm/ext/stylegan/LICENSE.txt).

### Tips and Tricks
Learning rate and area scale are the two most important parameters to scale when fitting a new sample. Optimal learning rates vary significantly depending on the neural field architecture used. 


### To Dos
- [x] Upload autoencoder weights and code


### Citation
```
@inproceedings{Chen2026DiffTLM,
  author = {Chen, Eric Ming and Lee, Jin Woo and Sitzmann, Vincent},
  title = {Reconstructing the Vocal Tract with Differentiable Acoustic Simulation},
  booktitle = {Proc. NeurIPS},
  year = {2026}
}
```
