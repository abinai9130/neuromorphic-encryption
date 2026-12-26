# Security Evaluation, Threat Model & Key-Space Analysis

This simulation **demonstrates keyless speckle/event autocorrelation reconstruction — not cryptographic encryption**. All measurements below come from running `evaluate_security.py` on the simulated forward model and a CPU-trained U-Net checkpoint (`32×32`, 5 epochs, seed `42`).

## 1. Threat Model

| Adversary capability | Impact on the current simulation |
| --- | --- |
| **Model-inversion / keyless decoder** (knows the architecture or has a trained U-Net, **no key**) | **Broken.** The U-Net takes only the autocorrelation and has no key input. It reconstructs alternate-seed ciphertexts with virtually identical accuracy (`ΔPCC = +0.0052`). |
| **Brute-force seed search** (knows the algorithm, tries seeds) | **Trivial.** `generate_speckle_pattern` passes a 32-bit integer seed to `numpy.random.RandomState` (`2^32 ≈ 4.29×10^9` states). |
| **Ciphertext-only statistical observer** | **Weak diffusion.** Autocorrelation re-introduces spatial correlation (`H=0.45`, `V=0.33`, `D=0.22`) and drops 8-bit entropy to `5.22` bits (ideal uniform: `8.0`). |
| **Chosen-plaintext / 1-pixel flip** | **Weak avalanche.** Flipping 1 center pixel yields `UACI = 1.56%` (ideal: `~33.3%`). |

## 2. Key-Space Reality Check

| Representation | Size | Brute-forceable? | Used by decryption model? |
| --- | --- | --- | --- |
| Implementation seed (`np.random.RandomState`) | `32 bits` (`4,294,967,296` states) | **Yes** | No |
| Theoretical 8-bit phase mask (`32×32` px) | `8,192 bits` | No (theoretical) | No |
| Theoretical 8-bit phase mask (`128×128` px) | `131,072 bits` | No (theoretical) | No |

## 3. Measured Key Sensitivity & Baselines (`n = 5` held-out sources, `10` alternate seeds)

Reproduce:

```bash
python evaluate_security.py --model checkpoints/best_model.pth --num-images 5 --num-alt-seeds 10 --output outputs/security
```

| Condition | Finite `n` | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| Trained U-Net (true seed `42`) | 5 | `0.6972 ± 0.1116` | `0.1826 ± 0.0950` | `8.42 ± 0.88` |
| Trained U-Net (10 alternate seeds) | 50 | `0.6920 ± 0.1031` | `0.1772 ± 0.0835` | `8.29 ± 1.05` |
| Untrained U-Net baseline | 5 | `0.1063 ± 0.1216` | `0.0456 ± 0.0963` | `5.68 ± 0.15` |
| Raw autocorrelation baseline | 5 | `0.1427 ± 0.0859` | `0.0194 ± 0.0109` | `8.97 ± 2.11` |

* **Paired `ΔPCC` (true seed − mean alternate seeds):** **`+0.0052 ± 0.0101`** (`n = 5`).
* **Interpretation:** While the trained U-Net clearly beats both the untrained network (`+0.59` PCC) and raw autocorrelation (`+0.55` PCC), it exhibits **no meaningful sensitivity to the scattering seed**.

## 4. Ciphertext Randomness & Avalanche Metrics (`n = 5` held-out sources)

Metrics are computed on 8-bit quantized `[0, 1]` arrays (speckle intensity is log-scaled and min-max normalized; accumulated events are min-max normalized).

| Pipeline stage | Entropy (bits, ideal `8.0`) | Corr H (ideal `0.0`) | Corr V (ideal `0.0`) | Corr D (ideal `0.0`) |
| --- | ---: | ---: | ---: | ---: |
| Plaintext | `0.93 ± 0.30` | `0.836 ± 0.051` | `0.883 ± 0.051` | `0.742 ± 0.083` |
| Speckle (log-normalized) | `7.29 ± 0.13` | `0.476 ± 0.309` | `0.260 ± 0.093` | `0.149 ± 0.116` |
| Accumulated events | `2.24 ± 0.32` | `0.306 ± 0.341` | `0.169 ± 0.081` | `0.089 ± 0.106` |
| Final autocorrelation | `5.22 ± 0.27` | `0.447 ± 0.337` | `0.330 ± 0.109` | `0.224 ± 0.178` |

Differential tests on the final autocorrelation:

| Test | NPCR % (ideal `99.61%`) | UACI % (ideal `~33.33%`) |
| --- | ---: | ---: |
| Key change (`seed` vs. `seed + 1`) | `97.19% ± 0.90%` | `4.90% ± 1.99%` |
| 1-pixel plaintext flip (same seed) | `91.17% ± 1.87%` | `1.56% ± 0.27%` |

*(High NPCR with very low UACI occurs because tiny floating-point ripples change many pixels by only 1–12 quantization levels after min-max scaling around the sharp autocorrelation peak.)*

## 5. Limitations & Path to Real Security Claims

1. **Scope accurately:** Present the legacy `UNet` pipeline as **simulated speckle-event reconstruction**, not cryptographic encryption.
2. **Real key dependence (implemented in Section 6 below):** Upgrade the 32-bit `RandomState` seed to a 256-bit `HMAC-SHA256` + PCG64 key path, condition the decoder via FiLM modulation (`KeyedUNet`) trained with contrastive wrong-key collapse, and wrap transmitted autocorrelations in a 256-bit authenticated cipher (`HMAC-SHA256-CTR-EtM`).
3. **Scale the benchmark:** Re-run `evaluate_security.py` on higher-resolution (`128×128` / `256×256`), fully converged checkpoints across multiple training seeds and external datasets.

## 6. Implemented Remediation: 256-bit `KeyedUNet` + AEAD Wrapper

We implemented all three upgrades while keeping the legacy keyless `UNet` intact for baseline comparison:

- **256-bit key path ([`utils/crypto.py`](../utils/crypto.py)):** replaces 32-bit `RandomState` seeds (`2^32`) with 32-byte keys (`2^256`, infeasible to brute force), `HMAC-SHA256` → PCG64 phase masks (`encrypt_image(..., key_bytes=...)`), and `HMAC-SHA256` counter-mode FiLM conditioning embeddings (`derive_key_vector`).
- **FiLM key-conditioned decoder ([`KeyedUNet`](../models/unet.py) + [`train_keyed.py`](../train_keyed.py)):** injects key-derived `(γ, β)` modulation at the bottleneck and every decoder stage, trained with contrastive wrong-key supervision (50% single-bit-flipped keys, 50% random 256-bit keys) pushing wrong-key reconstructions to uncorrelated noise.
- **256-bit AEAD wrapper (`encrypt_autocorrelation` / `decrypt_autocorrelation`):** `HMAC-SHA256-CTR-EtM` with a fresh 128-bit random nonce and 256-bit authentication tag (zero external dependencies; for production use AES-256-GCM / ChaCha20-Poly1305 from a vetted library such as `cryptography`).

### Measured `KeyedUNet` Right-Key vs. Wrong-Key Results (`32×32`, 25 epochs, `n = 5` held-out sources, `10` wrong keys each)

Reproduce:

```bash
python train_keyed.py --image_size 32 --epochs 25 --samples_per_image 2 --batch_size 4 --wrong_weight 1.5 --save_dir outputs/keyed_32 --checkpoint_dir checkpoints/keyed_32
python evaluate_security.py --model checkpoints/keyed_32/best_model.pth --num-images 5 --num-alt-seeds 10 --output outputs/security_keyed
```

| Condition | Finite `n` | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| Trained `KeyedUNet` (true 256-bit key) | 5 | **`0.7727 ± 0.0300`** | **`0.2018 ± 0.0479`** | **`11.09 ± 1.42`** |
| Trained `KeyedUNet` (1-bit-flipped keys) | 50 | **`0.1429 ± 0.2416`** | `0.0349 ± 0.0431` | `6.42 ± 0.80` |
| Trained `KeyedUNet` (random 256-bit wrong keys) | 50 | **`0.1041 ± 0.1985`** | `0.0326 ± 0.0439` | `6.25 ± 0.57` |
| Untrained `KeyedUNet` baseline | 5 | `-0.0344 ± 0.1848` | `0.0417 ± 0.0870` | `6.63 ± 0.28` |
| Raw autocorrelation baseline | 5 | `0.1401 ± 0.0941` | `0.0198 ± 0.0124` | `8.75 ± 1.91` |

* **Paired `ΔPCC` (true key − 1-bit-flipped keys):** **`+0.6298 ± 0.1176`** (vs. `+0.0052 ± 0.0101` for legacy keyless `UNet` — **~121× larger**)
* **Paired `ΔPCC` (true key − random wrong keys):** **`+0.6686 ± 0.1244`** (**~129× larger**)
* **Single-bit sensitivity caveat:** While FiLM conditioning creates strong *behavioral* key dependence inside this trained decoder (even a 1-bit key flip collapses mean PCC from `0.77` to `0.14`), it **does not** protect an unencrypted autocorrelation from an adversary who ignores the decoder and trains a separate keyless attacker U-Net. Always wrap the transmitted autocorrelation with the AEAD layer below for real confidentiality.

### Measured AEAD-Wrapped Ciphertext Metrics (`HMAC-SHA256-CTR-EtM`, `n = 5` held-out sources)

| Metric | Raw Autocorrelation | AEAD-Wrapped Ciphertext | Ideal 8-bit |
| --- | ---: | ---: | ---: |
| Shannon entropy (bits) | `5.22 ± 0.27` | **`7.81 ± 0.02`** | `8.00` |
| Adjacent correlation (H / V / D) | `0.447 / 0.330 / 0.224` | **`0.015 / -0.023 / 0.009`** | `0.000` |
| 1-bit key change NPCR | `97.19% ± 0.90%` | **`99.59% ± 0.04%`** | `99.61%` |
| 1-bit key change UACI | `4.90% ± 1.99%` | **`33.29% ± 0.79%`** | `33.33%` |
| 1-px plaintext flip NPCR (fresh nonce) | `91.17% ± 1.87%` | **`99.57% ± 0.22%`** | `99.61%` |
| 1-px plaintext flip UACI (fresh nonce) | `1.56% ± 0.27%` | **`32.92% ± 0.85%`** | `33.33%` |
| Wrong-key rejection (`50` trials) | `0%` | **`100% (50/50)`** | `100%` |
| 1-bit tamper rejection (`50` trials) | `0%` | **`100% (50/50)`** | `100%` |

## 7. Multi-Seed & `128×128` `KeyedUNet` Validation (ID + OOD)

To verify that `KeyedUNet` key collapse holds consistently across random seeds,
higher resolution, and out-of-distribution characters, we ran
[`run_keyed_matrix.py`](../run_keyed_matrix.py) across seeds `42, 123, 456` at
`32×32` (`25` ep, `samples_per_image=2`) and `128×128` (`15` ep,
`samples_per_image=1`):

```bash
python run_keyed_matrix.py --sizes 32 --seeds 42 123 456 --epochs 25 --samples-per-image 2 --output outputs/matrix_keyed --skip-existing
python run_keyed_matrix.py --sizes 128 --seeds 42 123 456 --epochs 15 --samples-per-image 1 --output outputs/matrix_keyed --skip-existing
python run_keyed_matrix.py --sizes 32 128 --seeds 42 123 456 --output outputs/matrix_keyed --aggregate-only
```

| Resolution | Group | Condition | Seeds | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `32×32` | ID | `trained_true_key` | 3 | **`0.6442 ± 0.1192`** | `0.1570 ± 0.0390` | `9.67 ± 1.42` |
| `32×32` | ID | `trained_1bit_flipped_keys` | 3 | `0.0978 ± 0.0682` | `0.0208 ± 0.0139` | `6.67 ± 0.28` |
| `32×32` | ID | `trained_random_wrong_keys` | 3 | `0.0731 ± 0.0351` | `0.0184 ± 0.0126` | `6.48 ± 0.24` |
| `32×32` | ID | `untrained_baseline` | 3 | `-0.0045 ± 0.0260` | `0.0161 ± 0.0222` | `6.70 ± 0.08` |
| `32×32` | ID Δ | `true − 1-bit flip` / `true − random` | 3 | **`+0.5464 ± 0.1224`** / **`+0.5711 ± 0.1069`** | — | — |
| `32×32` | OOD | `unseen_fonts` (true vs. 1-bit wrong) | 3 | **`0.5195 ± 0.0393`** vs. `0.0614 ± 0.0105` | `0.0727` vs. `0.0043` | `9.27` vs. `6.80` |
| `32×32` | OOD Δ | `unseen_fonts` (`true − 1-bit flip`) | 3 | **`+0.4582 ± 0.0310`** | — | — |
| `32×32` | OOD | `natural_grayscale` (true vs. 1-bit wrong) | 3 | `-0.0303 ± 0.0090` vs. `0.0082 ± 0.0236` | `0.0463` vs. `0.1200` | `9.45` vs. `14.36` |
| `128×128` | ID | `trained_true_key` | 3 | **`0.5029 ± 0.0202`** | `0.0445 ± 0.0204` | `6.67 ± 2.13` |
| `128×128` | ID | `trained_1bit_flipped_keys` | 3 | `0.1676 ± 0.0260` | `0.0474 ± 0.0052` | `6.34 ± 0.19` |
| `128×128` | ID | `trained_random_wrong_keys` | 3 | `0.1513 ± 0.0327` | `0.0499 ± 0.0063` | `6.18 ± 0.33` |
| `128×128` | ID | `untrained_baseline` | 3 | `0.0274 ± 0.0042` | `0.0653 ± 0.0231` | `6.58 ± 0.03` |
| `128×128` | ID Δ | `true − 1-bit flip` / `true − random` | 3 | **`+0.3353 ± 0.0080`** / **`+0.3516 ± 0.0276`** | — | — |
| `128×128` | OOD | `unseen_fonts` (true vs. 1-bit wrong) | 3 | **`0.4095 ± 0.0399`** vs. `0.1197 ± 0.0415` | `0.0074` vs. `0.0063` | `7.08` vs. `6.77` |
| `128×128` | OOD Δ | `unseen_fonts` (`true − 1-bit flip`) | 3 | **`+0.2898 ± 0.0630`** | — | — |
| `128×128` | OOD | `natural_grayscale` (true vs. 1-bit wrong) | 3 | `-0.0200 ± 0.0104` vs. `-0.0034 ± 0.0246` | `0.1591` vs. `0.2788` | `9.71` vs. `13.48` |

Key sensitivity reproduces across **every seed and both resolutions**, including
on unseen fonts (`+0.46` PCC at `32×32`, `+0.29` PCC at `128×128`), while
`natural_grayscale` remains near `PCC ≈ -0.02` to `-0.03` under the true key
due to the same autocorrelation phase/polarity limitation documented in
[`docs/experiments.md`](experiments.md).


