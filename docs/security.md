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

1. **Scope accurately:** Present the current pipeline as **simulated speckle-event reconstruction**, not cryptographic encryption.
2. **To introduce real key dependence:** Replace the 32-bit `RandomState` seed with a CSPRNG/full secret phase mask, remove the phase-erasing autocorrelation before decryption or add an authenticated keyed layer (e.g., AES-GCM / ChaCha20-Poly1305) around the optical representation, and condition the decoder on key-specific transforms so wrong-key PCC collapses near `0`.
3. **Scale the benchmark:** Re-run `evaluate_security.py` on higher-resolution (`128×128` / `256×256`), fully converged checkpoints across multiple training seeds and external datasets.
