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

## 2. Key Findings

1. **Severe OOD collapse on natural grayscale images:** Across every resolution,
   PCC drops to **`-0.03`** (effectively zero correlation) on `natural_grayscale`.
   The apparent increase in SSIM (`0.045 → 0.183 → 0.305`) at higher resolution
   reflects smoother local luminance patches inside the fixed `7×7` SSIM window
   rather than structural reconstruction.
2. **Modest font and glyph shift penalty:** Moving from the synthetic training
   font (`DejaVuSans-Bold`) to unseen serif/monospace/oblique fonts and unseen
   lowercase/symbol classes reduces PCC by `0.06–0.12` (`0.668 → 0.551` at
   `32×32`, `0.590 → 0.485` at `128×128`, `0.549 → 0.487` at `256×256`), with
   low variance across seeds (`SD = 0.007–0.035`).
3. **High-resolution runs need GPU convergence budgets:** At `128×128` and
   `256×256`, BatchNorm running statistics lag during epochs 1–5 (validation
   loss flat near `+0.15` to `+0.19`) before dropping sharply around epoch 6.
   The 8-epoch CPU `256×256` run has not yet plateaued; full paper-scale
   convergence requires GPU training with more scattering conditions per image.
4. **High variance on 5-image ID test splits:** With 50 base images split
   `40 / 5 / 5`, single-seed ID test PCC swings substantially across seeds
   (`SD = 0.07–0.10`), underscoring the need for larger external datasets and
   multi-seed reporting.

## 3. Running the Full Paper-Scale GPU Matrix

Use [`examples/experiments/gpu_paper_scale.json`](../examples/experiments/gpu_paper_scale.json)
(`128×128` and `256×256`, 5 seeds `[42, 123, 456, 789, 1024]`, 8 scattering
conditions per image, 50 epochs, early stopping patience `10`):

```bash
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
