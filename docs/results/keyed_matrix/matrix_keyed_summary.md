| Resolution | Group | Condition | Seeds | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 32×32 | ID | `trained_true_key` | 3 | 0.6442 ± 0.1192 | 0.1570 ± 0.0390 | 9.67 ± 1.42 |
| 32×32 | ID | `trained_1bit_flipped_keys` | 3 | 0.0978 ± 0.0682 | 0.0208 ± 0.0139 | 6.67 ± 0.28 |
| 32×32 | ID | `trained_random_wrong_keys` | 3 | 0.0731 ± 0.0351 | 0.0184 ± 0.0126 | 6.48 ± 0.24 |
| 32×32 | ID | `untrained_baseline` | 3 | -0.0045 ± 0.0260 | 0.0161 ± 0.0222 | 6.70 ± 0.08 |
| 32×32 | ID | `raw_autocorr_baseline` | 3 | 0.0955 ± 0.0391 | 0.0136 ± 0.0056 | 9.06 ± 0.35 |
| 32×32 | ID Δ | `paired_delta_pcc_true_minus_1bit_flip` | 3 | **0.5464 ± 0.1224** | — | — |
| 32×32 | ID Δ | `paired_delta_pcc_true_minus_random_wrong` | 3 | **0.5711 ± 0.1069** | — | — |
| 32×32 | OOD | `unseen_fonts_true_key` | 3 | 0.5195 ± 0.0393 | 0.0727 ± 0.0202 | 9.27 ± 2.31 |
| 32×32 | OOD | `unseen_fonts_1bit_wrong` | 3 | 0.0614 ± 0.0105 | 0.0043 ± 0.0008 | 6.80 ± 0.28 |
| 32×32 | OOD | `natural_grayscale_true_key` | 3 | -0.0303 ± 0.0090 | 0.0463 ± 0.0081 | 9.45 ± 0.56 |
| 32×32 | OOD | `natural_grayscale_1bit_wrong` | 3 | 0.0082 ± 0.0236 | 0.1200 ± 0.0833 | 14.36 ± 1.83 |
| 32×32 | OOD Δ | `unseen_fonts_delta_pcc_true_minus_1bit` | 3 | **0.4582 ± 0.0310** | — | — |
| 32×32 | OOD Δ | `natural_grayscale_delta_pcc_true_minus_1bit` | 3 | **-0.0385 ± 0.0206** | — | — |
| 128×128 | ID | `trained_true_key` | 3 | 0.5029 ± 0.0202 | 0.0445 ± 0.0204 | 6.67 ± 2.13 |
| 128×128 | ID | `trained_1bit_flipped_keys` | 3 | 0.1676 ± 0.0260 | 0.0474 ± 0.0052 | 6.34 ± 0.19 |
| 128×128 | ID | `trained_random_wrong_keys` | 3 | 0.1513 ± 0.0327 | 0.0499 ± 0.0063 | 6.18 ± 0.33 |
| 128×128 | ID | `untrained_baseline` | 3 | 0.0274 ± 0.0042 | 0.0653 ± 0.0231 | 6.58 ± 0.03 |
| 128×128 | ID | `raw_autocorr_baseline` | 3 | 0.0143 ± 0.0064 | 0.0316 ± 0.0106 | 8.77 ± 0.26 |
| 128×128 | ID Δ | `paired_delta_pcc_true_minus_1bit_flip` | 3 | **0.3353 ± 0.0080** | — | — |
| 128×128 | ID Δ | `paired_delta_pcc_true_minus_random_wrong` | 3 | **0.3516 ± 0.0276** | — | — |
| 128×128 | OOD | `unseen_fonts_true_key` | 3 | 0.4095 ± 0.0399 | 0.0074 ± 0.0012 | 7.08 ± 2.64 |
| 128×128 | OOD | `unseen_fonts_1bit_wrong` | 3 | 0.1197 ± 0.0415 | 0.0063 ± 0.0005 | 6.77 ± 0.55 |
| 128×128 | OOD | `natural_grayscale_true_key` | 3 | -0.0200 ± 0.0104 | 0.1591 ± 0.0176 | 9.71 ± 0.27 |
| 128×128 | OOD | `natural_grayscale_1bit_wrong` | 3 | -0.0034 ± 0.0246 | 0.2788 ± 0.0120 | 13.48 ± 0.23 |
| 128×128 | OOD Δ | `unseen_fonts_delta_pcc_true_minus_1bit` | 3 | **0.2898 ± 0.0630** | — | — |
| 128×128 | OOD Δ | `natural_grayscale_delta_pcc_true_minus_1bit` | 3 | **-0.0166 ± 0.0165** | — | — |
