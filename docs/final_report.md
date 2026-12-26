# Neuromorphic Encryption — Executive Research Report

This page consolidates the four experimental and engineering pillars completed
in `abinai9130/neuromorphic-encryption`, separating verified simulation findings
from remaining GPU and physical-lab items.

> **Bottom line:** The original speckle/event/autocorrelation U-Net pipeline is
> **keyless optical reconstruction** (`ΔPCC = +0.0052`), not cryptographic
> encryption. Adding a 256-bit key path, FiLM-conditioned `KeyedUNet`, and
> `HMAC-SHA256-CTR-EtM` AEAD wrapper achieves strong behavioral wrong-key collapse
> across seeds and resolutions (`ID ΔPCC = +0.55` at `32×32`, `+0.34` at
> `128×128`; `OOD unseen_fonts ΔPCC = +0.46` / `+0.29`) and near-ideal ciphertext
> randomness (`7.81` bits entropy, `99.59%` NPCR, `33.29%` UACI, `100%` tamper
> rejection). Across all models, arbitrary natural grayscale photographs remain
> ill-posed from a single unconstrained autocorrelation (`PCC ≈ -0.03`).

---

## 1. Multi-Seed Reconstruction Matrix (`UNet`, Synthetic Baseline)

Details: [`docs/experiments.md`](experiments.md) · Runner: [`run_experiments.py`](../run_experiments.py)

| Resolution | Epochs | Held-out ID PCC | OOD `unseen_fonts` PCC | OOD `natural_grayscale` PCC | Convergence Status (CPU, 3 seeds) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `32×32` | 20 | `0.6680 ± 0.1008` | `0.5514 ± 0.0073` | `-0.0305 ± 0.0056` | Plateaued (`val_loss = -0.5277 ± 0.0882`) |
| `128×128` | 15 | `0.5902 ± 0.0779` | `0.4850 ± 0.0225` | `-0.0293 ± 0.0008` | Plateaued epochs 11–14 (`-0.4734 ± 0.0844`) |
| `256×256` | 8 | `0.5487 ± 0.0726` | `0.4866 ± 0.0347` | `-0.0302 ± 0.0047` | Still improving (`-0.4198 ± 0.0827`) |
| `256×256` | 16–20 | **`0.5739 ± 0.0563`** | `0.4570 ± 0.0179` | `-0.0303 ± 0.0015` | Early-stopped (`-0.4719 ± 0.0927`, `+0.67 dB` PSNR) |

## 2. Cryptographic & Key-Conditioning Upgrade (`KeyedUNet` + AEAD)

Details: [`docs/security.md`](security.md) · Modules: [`utils/crypto.py`](../utils/crypto.py), [`train_keyed.py`](../train_keyed.py), [`run_keyed_matrix.py`](../run_keyed_matrix.py)

| System | Key Space | ID True Key PCC | ID 1-bit Wrong PCC | Paired `ΔPCC` (True − 1-bit) | OOD `unseen_fonts` `ΔPCC` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Legacy keyless `UNet` (`32×32`, 1 seed) | `32 bits` | `0.6972 ± 0.1116` | `0.6920 ± 0.1031` | `+0.0052 ± 0.0101` | — |
| `KeyedUNet` FiLM (`32×32`, 3 seeds) | **`256 bits`** | `0.6442 ± 0.1192` | `0.0978 ± 0.0682` | **`+0.5464 ± 0.1224`** | **`+0.4582 ± 0.0310`** |
| `KeyedUNet` FiLM (`128×128`, 3 seeds) | **`256 bits`** | `0.5029 ± 0.0202` | `0.1676 ± 0.0260` | **`+0.3353 ± 0.0080`** | **`+0.2898 ± 0.0630`** |

**AEAD-wrapped autocorrelation (`HMAC-SHA256-CTR-EtM`, 256-bit key, 128-bit nonce):**
- Entropy: **`7.81 ± 0.02` bits** (raw autocorr `5.22`, ideal `8.00`)
- Adjacent correlation (H/V/D): **`0.015 / -0.023 / 0.009`** (raw `0.447 / 0.330 / 0.224`, ideal `0.000`)
- 1-bit key change NPCR / UACI: **`99.59% / 33.29%`** (ideal `99.61% / 33.33%`)
- Wrong-key & 1-bit tamper rejection: **`100%` (`50/50` each)**

*Security caveat:* FiLM conditioning provides behavioral key dependence inside
the trained decoder; cryptographic confidentiality against an attacker holding
raw autocorrelation requires the AEAD wrapper (prefer AES-256-GCM /
ChaCha20-Poly1305 in production).

## 3. Leak-Free Mixed-Domain OOD Physics Diagnosis

Details: [`docs/experiments.md` §4](experiments.md#4-leak-free-mixed-domain-ood-physics-diagnosis)

Training on 116 leak-free images (50 synthetic + 36 crops from 9 `skimage.data`
images strictly disjoint from all 13 OOD test images + 30 procedural
continuous-tone scenes; enforced by unit test):

- **What improved:** Natural grayscale **PSNR jumped `+2.1–2.7 dB`** (`32×32`:
  `8.99 → 11.64 dB`; `128×128`: `8.89 → 11.01 dB`), **SSIM rose `+0.05–0.06`**,
  and compact dark-background targets improved (`clock`: `+0.364 → +0.481`,
  `shepp_logan_phantom`: `+0.145 → +0.238`).
- **What stayed limited:** Mean natural PCC remained near zero (`-0.027` to
  `-0.039`) because bright-background / dense scenes (`horse` `-0.544`, `camera`
  `-0.375`, `page` `-0.169`, `text` `-0.118`) cancel positive ones. Polarity
  inversion (`1 - image`) created a `1-to-2` label contradiction because
  autocorrelation discards contrast sign.
- **Implication:** General natural-image recovery requires preserving Fourier
  phase and contrast polarity (e.g., direct event-frame decoding or a reference
  beam), not data augmentation alone.

## 4. Open Items (Require GPU or Physical Lab Data)

1. **Paper-scale GPU matrix + external datasets (MNIST / Fashion-MNIST):** Run
   [`notebooks/gpu_paper_scale.ipynb`](../notebooks/gpu_paper_scale.ipynb) with
   [`requirements-gpu.txt`](../requirements-gpu.txt) (`torch==2.8.0+cu126`, 5
   seeds, `samples_per_image=8`, 50 epochs) and fold the resulting
   `matrix_summary.json` into [`docs/experiments.md`](experiments.md).
2. **Real-world audit gaps ([`docs/audit.md`](audit.md)):**
   - Matched raw reference and reconstruction arrays for `evaluate_pairs.py`.
   - Original acquisition metadata (sensor model, laser wavelength, timing, cost).
   - Missing original AVIs for outputs `1, 4, 6–10`; MJPEG decode failures in
     outputs `2`, `14`, `22`, `26`; unconfirmed Figure 6 panels A & B sources.

## Verification Status

- **Automated tests:** `52` unit tests passing (`0` skipped), including
  monitoring (`streamlit` + `tensorboard`), crypto/AEAD/KeyedUNet, matrix
  aggregation, and zero-leakage assertions.
- **Refreshed example:** [`examples/cpu/`](../examples/cpu) includes a matched
  30-epoch `run_config.json`, `history.json`, and `test/summary.json`
  (`PCC = 0.7481 ± 0.0874`, `SSIM = 0.1987 ± 0.0847`, `PSNR = 10.85 ± 1.00 dB`).
