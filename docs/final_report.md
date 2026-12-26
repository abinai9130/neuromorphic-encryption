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

## 1. Multi-Seed Reconstruction Matrix (`UNet`, CPU + Full GPU Paper-Scale)

Details: [`docs/experiments.md`](experiments.md) · Runner: [`run_experiments.py`](../run_experiments.py)

| Compute | Resolution | Seeds | Epochs / Mode | Held-out ID PCC / PSNR | OOD `unseen_fonts` PCC / PSNR | OOD MNIST PCC | OOD `natural_grayscale` PCC |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| CPU | `32×32` | 3 | 20 ep, `s/img=2` | `0.6680 ± 0.1008` / `11.25 dB` | `0.5514 ± 0.0073` / `12.50 dB` | — | `-0.0305 ± 0.0056` |
| CPU | `128×128` | 3 | 15 ep, `s/img=1` | `0.5902 ± 0.0779` / `8.91 dB` | `0.4850 ± 0.0225` / `9.49 dB` | — | `-0.0293 ± 0.0008` |
| CPU | `256×256` | 3 | 16–20 ep, `s/img=1` | `0.5739 ± 0.0563` / `9.15 dB` | `0.4570 ± 0.0179` / `9.38 dB` | — | `-0.0303 ± 0.0015` |
| **T4 GPU** | **`128×128`** | **5** | **30.6 ep avg, `s/img=8`** | **`0.6025 ± 0.0582` / `17.34 dB`** | **`0.6699 ± 0.0068` / `20.94 dB`** | **`0.4763 ± 0.0282`** | `-0.0224 ± 0.0203` |
| **T4 GPU** | **`256×256`** | **5** | **35.8 ep avg, `s/img=8`** | **`0.5993 ± 0.0815` / `16.03 dB`** | **`0.6598 ± 0.0123` / `19.15 dB`** | **`0.4793 ± 0.0227`** | `-0.0272 ± 0.0047` |

*(Full GPU matrix ran on Google Colab `Tesla T4` via [`notebooks/gpu_paper_scale.ipynb`](../notebooks/gpu_paper_scale.ipynb); `4,000` MNIST evaluations per resolution — best digit `8` at `+0.570`, hardest `1` at `+0.402`.)*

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

## 4. Open Items (Require Physical Lab Data)

1. ~~**Paper-scale GPU matrix + MNIST:**~~ **Completed** on Colab `Tesla T4`
   (see §1 above and [`docs/experiments.md` §5](experiments.md#5-full-5-seed-paper-scale-gpu-matrix--mnist-tesla-t4)).
   *(Optional: run with `EXPORT_EXTERNAL_DATASET = 'fashion_mnist'` for a second external dataset.)*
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
