# Multi-Seed Resolution Matrix & OOD Generalization

This document records the multi-seed, multi-resolution experiment matrix run with
[`run_experiments.py`](../run_experiments.py) and
[`utils/ood.py`](../utils/ood.py), plus instructions for running the full
paper-scale GPU configuration.

## 1. Reproducible CPU Matrix Results

- **Preset:** [`examples/experiments/cpu_matrix.json`](../examples/experiments/cpu_matrix.json)
- **Hardware:** 4-core CPU (`torch 2.8.0+cpu`, CUDA unavailable, Python 3.12.16)
- **Seeds:** `42`, `123`, `456` (`n = 3` per resolution; 9 total training runs)
- **Training setup:**
  - `32×32`: 20 epochs, `samples_per_image = 2` (80 train / 10 val / 10 held-out test per epoch), `batch_size = 4`, mean train time `60.3 ± 2.4 s/seed`
  - `128×128`: 15 epochs, `samples_per_image = 1` (40 train / 5 val / 5 held-out test per epoch), `batch_size = 4`, mean train time `82.8 ± 5.1 s/seed`
  - `256×256`: 8 epochs, `samples_per_image = 1` (40 train / 5 val / 5 held-out test per epoch), `batch_size = 4`, mean train time `164.5 ± 5.0 s/seed` (`n = 2` timed; seed `42` resumed epoch 8 after a command timeout)
- **OOD evaluation suites (zero-download, deterministic scattering per seed):**
  - **Unseen fonts (`unseen_fonts`, 24 images):** uppercase, lowercase, digits, and symbols (`A B E G H K M N Q R S X a e g m n r 3 5 8 @ & #`) rendered in `DejaVuSerif-Bold`, `DejaVuSansMono`, `FreeMonoOblique`, and `FreeMonoBold` (all distinct from the training font `DejaVuSans-Bold`).
  - **Natural grayscale (`natural_grayscale`, 13 images):** `camera`, `coins`, `moon`, `clock`, `astronaut` (luminance), `text`, `page`, `brick`, `grass`, `gravel`, `shepp_logan_phantom`, `checkerboard`, and `horse` from `skimage.data`.

### Aggregated Metrics Across Seeds (mean ± sample SD, `ddof=1`)

| Resolution | Split | Seeds | Pairs/seed | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 32×32 | Held-out ID test | 3 | 10 | `0.6680 ± 0.1008` | `0.1652 ± 0.0234` | `11.25 ± 0.72` |
| 32×32 | OOD: Unseen fonts | 3 | 24 | `0.5514 ± 0.0073` | `0.0922 ± 0.0019` | `12.50 ± 0.40` |
| 32×32 | OOD: Natural grayscale | 3 | 13 | `-0.0305 ± 0.0056` | `0.0451 ± 0.0114` | `8.99 ± 0.28` |
| 128×128 | Held-out ID test | 3 | 5 | `0.5902 ± 0.0779` | `0.0487 ± 0.0114` | `8.91 ± 1.53` |
| 128×128 | OOD: Unseen fonts | 3 | 24 | `0.4850 ± 0.0225` | `0.0121 ± 0.0021` | `9.49 ± 1.68` |
| 128×128 | OOD: Natural grayscale | 3 | 13 | `-0.0293 ± 0.0008` | `0.1827 ± 0.0172` | `8.89 ± 0.47` |
| 256×256 | Held-out ID test | 3 | 5 | `0.5487 ± 0.0726` | `0.0708 ± 0.0174` | `8.48 ± 0.53` |
| 256×256 | OOD: Unseen fonts | 3 | 24 | `0.4866 ± 0.0347` | `0.0241 ± 0.0009` | `8.71 ± 1.45` |
| 256×256 | OOD: Natural grayscale | 3 | 13 | `-0.0302 ± 0.0047` | `0.3051 ± 0.0089` | `9.67 ± 0.24` |

### Convergence Summary (Combined NPCC + 0.5 MSE Validation Loss)

| Resolution | Epochs | Best Val Loss (mean ± SD) | Range | Status |
| :--- | :---: | :---: | :---: | :--- |
| `32×32` | 20 | `-0.5277 ± 0.0882` | `[-0.6247, -0.4522]` | Plateaued by epochs 15–20 |
| `128×128` | 15 | `-0.4734 ± 0.0844` | `[-0.5693, -0.4103]` | Steep drop epochs 6–8; plateaued epochs 11–14 |
| `256×256` | 8 | `-0.4198 ± 0.0827` | `[-0.5119, -0.3516]` | **Still improving** at epoch 8 after BatchNorm transition at epochs 6–7 |

### 256×256 Convergence Follow-Up (CPU, 20 Epochs, Patience 6)

To confirm the post-epoch-8 plateau observed above, we ran
[`examples/experiments/cpu_256_convergence.json`](../examples/experiments/cpu_256_convergence.json)
(`256×256`, `samples_per_image = 1`, `epochs = 20`, `patience = 6`, seeds `42, 123, 456`):

- **Per-seed stopping & best validation loss:**
  - Seed `42`: best epoch `12` (`-0.4442`), early-stopped at epoch `18`
  - Seed `123`: best epoch `18` (`-0.3962`), completed epoch `20`
  - Seed `456`: best epoch `10` (`-0.5753`), early-stopped at epoch `16`
  - Mean best val loss: **`-0.4719 ± 0.0927`** (down from `-0.4198 ± 0.0827` at 8 epochs)

| Split | Budget | Seeds | Pairs/seed | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Held-out ID test | 8 ep (initial) | 3 | 5 | `0.5487 ± 0.0726` | `0.0708 ± 0.0174` | `8.48 ± 0.53` |
| Held-out ID test | 16–20 ep (converged) | 3 | 5 | **`0.5739 ± 0.0563`** | **`0.0787 ± 0.0196`** | **`9.15 ± 1.04`** |
| OOD: Unseen fonts | 8 ep (initial) | 3 | 24 | `0.4866 ± 0.0347` | `0.0241 ± 0.0009` | `8.71 ± 1.45` |
| OOD: Unseen fonts | 16–20 ep (converged) | 3 | 24 | `0.4570 ± 0.0179` | `0.0252 ± 0.0009` | `9.38 ± 1.51` |
| OOD: Natural grayscale | 8 ep (initial) | 3 | 13 | `-0.0302 ± 0.0047` | `0.3051 ± 0.0089` | `9.67 ± 0.24` |
| OOD: Natural grayscale | 16–20 ep (converged) | 3 | 13 | `-0.0303 ± 0.0015` | `0.2624 ± 0.0219` | `8.79 ± 0.29` |

Training `256×256` to early stopping improves held-out ID fidelity
(`+0.025` PCC, `+0.67` dB PSNR, tighter seed SD), but slightly lowers
`unseen_fonts` PCC (`-0.030`) and leaves `natural_grayscale` flat at
**`PCC = -0.0303`** — confirming that OOD collapse is driven by training-set
diversity (only 40 synthetic glyph sources), not insufficient epochs. *(Note: in
the ragged mean validation curve after epoch 16, early-stopped seeds drop out
of the average, so only the per-seed curves reflect individual trajectories.)*

## 2. Key Findings

1. **Severe OOD collapse on natural grayscale images:** Across every resolution
   (and even after `256×256` early stopping), PCC drops to **`-0.03`**
   (effectively zero correlation) on `natural_grayscale`. The apparent increase
   in SSIM (`0.045 → 0.183 → 0.305` / `0.262`) at higher resolution reflects
   smoother local luminance patches inside the fixed `7×7` SSIM window rather
   than structural reconstruction.
2. **Modest font and glyph shift penalty:** Moving from the synthetic training
   font (`DejaVuSans-Bold`) to unseen serif/monospace/oblique fonts and unseen
   lowercase/symbol classes reduces PCC by `0.06–0.12` (`0.668 → 0.551` at
   `32×32`, `0.590 → 0.485` at `128×128`, `0.574 → 0.457` at converged
   `256×256`), with low variance across seeds (`SD = 0.007–0.035`).
3. **High-resolution BatchNorm transition:** At `128×128` and `256×256`,
   BatchNorm running statistics lag during epochs 1–5 (validation loss flat
   near `+0.12` to `+0.19`) before dropping sharply around epoch 6 and
   plateauing by epochs 10–18.
4. **High variance on 5-image ID test splits:** With 50 base images split
   `40 / 5 / 5`, single-seed ID test PCC swings substantially across seeds
   (`SD = 0.06–0.10`), underscoring the need for larger external datasets and
   multi-seed reporting.

## 3. Running the Full Paper-Scale GPU Matrix

> **GPU install note:** Do **not** install `requirements.txt` (or run
> `setup-cloud.sh`) on a GPU machine because it pins `torch==2.8.0+cpu`. Use
> [`requirements-gpu.txt`](../requirements-gpu.txt) (`torch==2.8.0+cu126`) or
> the turnkey notebook
> [`notebooks/gpu_paper_scale.ipynb`](../notebooks/gpu_paper_scale.ipynb)
> (Colab / Kaggle ready, with optional MNIST / Fashion-MNIST PNG export and
> automatic results zip download).

Use [`examples/experiments/gpu_paper_scale.json`](../examples/experiments/gpu_paper_scale.json)
(`128×128` and `256×256`, 5 seeds `[42, 123, 456, 789, 1024]`, 8 scattering
conditions per image, 50 epochs, early stopping patience `10`):

```bash
pip install -r requirements-gpu.txt
python run_experiments.py \
  --config examples/experiments/gpu_paper_scale.json \
  --skip-existing
```

To include external datasets (such as exported MNIST or Fashion-MNIST PNGs):

```bash
python run_experiments.py \
  --config examples/experiments/gpu_paper_scale.json \
  --ood-dir data/mnist_png \
  --max-external-images 200 \
  --skip-existing
```

All outputs are written to the configured output directory:
- `matrix_runs.csv` — per-seed × resolution × split metrics
- `matrix_summary.json` — mean, sample SD, min, and max across seeds
- `matrix_summary.md` — ready-to-paste Markdown table
- `matrix_comparison.png` — grouped ID/OOD bar chart and validation curves

## 4. Leak-Free Mixed-Domain Training & OOD Physics Diagnosis

To test whether the **`PCC ≈ -0.03`** natural-grayscale failure was caused purely by
training-set diversity, we added `dataset_mode="mixed"` in
[`utils/dataset.py`](../utils/dataset.py) (116 base images per seed):
- **50 synthetic glyphs/shapes/noise** (`DejaVuSans-Bold`, keeping every font in
  `UNSEEN_FONT_CANDIDATES` held out)
- **36 real natural crops** from 9 `skimage.data` images **strictly disjoint**
  from the 13 OOD test images (`chelsea`, `coffee`, `cell`, `hubble_deep_field`,
  `immunohistochemistry`, `microaneurysms`, `retina`, `rocket`, `colorwheel`;
  enforced by unit test in [`tests/test_experiments.py`](../tests/test_experiments.py))
- **30 procedural continuous-tone scenes** (linear gradients, sinusoidal waves,
  and layered Gaussian blobs)

Reproduce with [`examples/experiments/cpu_mixed_ood.json`](../examples/experiments/cpu_mixed_ood.json):

```bash
python run_experiments.py --config examples/experiments/cpu_mixed_ood.json --sizes 32 --epochs 25 --skip-existing
python run_experiments.py --config examples/experiments/cpu_mixed_ood.json --sizes 128 --epochs 12 --skip-existing
```

### Before vs. After (3 seeds: `42, 123, 456`, mean ± sample SD)

| Resolution | Training Mode | Held-out ID PCC | OOD `unseen_fonts` PCC | OOD `natural_grayscale` PCC | Natural SSIM | Natural PSNR (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `32×32` | Synthetic-only (baseline) | **`0.6680 ± 0.1008`** | **`0.5514 ± 0.0073`** | `-0.0305 ± 0.0056` | `0.0451 ± 0.0114` | `8.99 ± 0.28` |
| `32×32` | Mixed + polarity inversion *(ablation)* | `0.2760 ± 0.0366` | `0.4495 ± 0.0628` | **`-0.0002 ± 0.0393`** | **`0.1468 ± 0.0128`** | **`13.57 ± 0.63`** |
| `32×32` | Mixed (no inversion, final) | `0.3108 ± 0.0319` | `0.5074 ± 0.0189` | `-0.0394 ± 0.0088` | `0.0981 ± 0.0025` | `11.64 ± 0.45` |
| `128×128` | Synthetic-only (baseline) | **`0.5902 ± 0.0779`** | **`0.4850 ± 0.0225`** | `-0.0293 ± 0.0008` | `0.1827 ± 0.0172` | `8.89 ± 0.47` |
| `128×128` | Mixed (no inversion, final) | `0.2959 ± 0.0656` | `0.4465 ± 0.0431` | `-0.0266 ± 0.0094` | **`0.2428 ± 0.0181`** | **`11.01 ± 0.44`** |

### Why Mean Natural PCC Remains Near Zero (Physics Diagnosis)

1. **Polarity-inversion ablation:** Adding random polarity inversion (`1 - image`)
   initially pushed natural PSNR up **`+4.58 dB`** (`8.99 → 13.57 dB`) and SSIM
   `3.25×` (`0.045 → 0.147`), because inverting creates a `1-to-2` label
   contradiction (autocorrelation discards contrast sign), pulling predictions
   toward flat mid-gray. Removing inversion restored `unseen_fonts` (`0.450 →
   0.507` PCC) and ID convergence (`train_loss`: `-0.148 → -0.314`) while still
   improving natural SSIM and PSNR (`+2.1–2.7 dB`) at both resolutions.
2. **Per-image breakdown (`32×32` seed `42`, mixed no-inversion):**
   - **Compact bright-on-dark scenes succeed:** `clock` **`+0.481`** (up from
     `+0.364`), `shepp_logan_phantom` **`+0.238`** (up from `+0.145`), and
     low-mean held-out ID crops score `+0.55` to `+0.71` PCC.
   - **Bright-background / dense scenes cancel out the mean:** `horse`
     (`-0.544`), `camera` (`-0.375`), `page` (`-0.169`), and `text` (`-0.118`).
3. **Conclusion:** Recovering arbitrary natural photographs from a **single
   unconstrained autocorrelation** `IFFT(|FFT(I_events)|²)` is fundamentally
   ill-posed (Fourier phase, 180° orientation, and contrast polarity are all
   discarded). Mixed-domain training improves continuous-tone PSNR (`+2.1–2.7 dB`)
   and SSIM (`+0.05–0.06`) and boosts compact dark-background targets, but full
   natural-image reconstruction requires preserving phase/polarity (e.g., direct
   event-frame decoding or a reference beam) rather than data augmentation alone.

## 5. Full 5-Seed Paper-Scale GPU Matrix + MNIST (`Tesla T4`)

Executed via [`notebooks/gpu_paper_scale.ipynb`](../notebooks/gpu_paper_scale.ipynb)
on Google Colab (`Tesla T4`, `torch 2.8.0+cu126`, Python `3.13.18`, `2` vCPUs)
using [`examples/experiments/gpu_paper_scale.json`](../examples/experiments/gpu_paper_scale.json)
(`128×128` and `256×256`, **5 seeds** `42, 123, 456, 789, 1024`,
`samples_per_image = 8`, `50` epochs, early stopping `patience = 10`,
`min_delta = 0.0005`, `ood_samples_per_image = 4`, plus **200 MNIST test PNGs**
→ `800` external OOD pairs per seed).

### Aggregated Results Across 5 Seeds (mean ± sample SD, `ddof=1`)

| Resolution | Split | Seeds | Pairs/seed | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `128×128` | Held-out ID test | 5 | 40 | **`0.6025 ± 0.0582`** | `0.0453 ± 0.0191` | **`17.34 ± 4.62`** |
| `128×128` | OOD: Unseen fonts | 5 | 96 | **`0.6699 ± 0.0068`** | `0.0211 ± 0.0137` | **`20.94 ± 3.15`** |
| `128×128` | OOD: MNIST (`external_dir`) | 5 | 800 | **`0.4763 ± 0.0282`** | `0.0310 ± 0.0068` | **`11.38 ± 0.90`** |
| `128×128` | OOD: Natural grayscale | 5 | 52 | `-0.0224 ± 0.0203` | `0.1666 ± 0.0208` | `8.65 ± 0.39` |
| `256×256` | Held-out ID test | 5 | 40 | **`0.5993 ± 0.0815`** | `0.0358 ± 0.0194` | **`16.03 ± 4.17`** |
| `256×256` | OOD: Unseen fonts | 5 | 96 | **`0.6598 ± 0.0123`** | `0.0107 ± 0.0072` | **`19.15 ± 2.72`** |
| `256×256` | OOD: MNIST (`external_dir`) | 5 | 800 | **`0.4793 ± 0.0227`** | `0.0399 ± 0.0087` | **`11.63 ± 0.41`** |
| `256×256` | OOD: Natural grayscale | 5 | 52 | `-0.0272 ± 0.0047` | `0.2441 ± 0.0201` | `8.56 ± 0.39` |

### Convergence & Timing (`Tesla T4`, `num_workers=0`)

| Resolution | Best Val Loss (mean ± SD) | Val Loss Range | Epochs Completed | Train Time / Seed |
| :--- | :---: | :---: | :---: | :---: |
| `128×128` | **`-0.5445 ± 0.0911`** | `[-0.6977, -0.4598]` | `30.6 ± 8.5` (22–44) | `146.2 ± 39.2 s` (~`2.4 min`) |
| `256×256` | **`-0.5305 ± 0.0920`** | `[-0.6835, -0.4405]` | `35.8 ± 7.9` (27–45) | `496.2 ± 110.2 s` (~`8.3 min`) |

### Key GPU Findings

1. **Massive jump in PSNR and unseen-font generalization:** Compared to the
   low-budget CPU runs (`samples_per_image=1`), full GPU training
   (`samples_per_image=8`, early stopping) lifted `128×128` held-out ID PSNR by
   **`+8.43 dB`** (`8.91 → 17.34 dB`), `256×256` ID PSNR by **`+6.88 dB`**
   (`9.15 → 16.03 dB`), and `unseen_fonts` PCC by **`+0.185` to `+0.203`**
   (`0.485 → 0.670` at `128×128`, `0.457 → 0.660` at `256×256`, with razor-tight
   cross-seed SD `0.007–0.012`).
2. **Real external MNIST transfer (`4,000` evaluations/resolution):** Without
   ever seeing handwritten digits during training, the model achieves **`0.4763 ±
   0.0282`** PCC (`11.38 dB`) at `128×128` and **`0.4793 ± 0.0227`** PCC
   (`11.63 dB`) at `256×256`. Per-digit mean PCC across all 5 seeds:
   - Best: **`8`** (`+0.563` / `+0.570`), **`4`** (`+0.525` / `+0.534`), **`9`** (`+0.530` / `+0.527`), **`6`** (`+0.515` / `+0.531`)
   - Hardest: **`1`** (`+0.402` / `+0.411`), **`2`** (`+0.440` / `+0.447`), **`5`** (`+0.447` / `+0.446`)
3. **Natural-grayscale limit holds at full GPU scale:** Even after 30–45 epochs
   with 8× scattering conditions and 5 seeds, `natural_grayscale` remains flat
   at **`-0.0224 ± 0.0203`** (`128×128`) and **`-0.0272 ± 0.0047`**
   (`256×256`), confirming Section 4's physics conclusion.


