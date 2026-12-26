"""Key-sensitivity, baseline, and ciphertext-randomness metrics.

These metrics quantify whether the simulated speckle/event/autocorrelation
pipeline behaves like cryptographic encryption or like keyless optical
reconstruction. All image-intensity metrics operate on 2D arrays normalized
to [0, 1].
"""
from __future__ import annotations

import math

import numpy as np
import torch

from utils.evaluation import score
from utils.speckle_physics import encrypt_image

IDEAL_8BIT_ENTROPY = 8.0
IDEAL_8BIT_NPCR = 100.0 * (255.0 / 256.0)   # 99.609375%
IDEAL_8BIT_UACI = 100.0 * (85.0 / 256.0)    # 33.203125% (exact 255->~33.46% continuous)
IDEAL_UACI_CONTINUOUS = 100.0 * (1.0 / 3.0) # 33.3333...%


def _as_unit_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected a non-empty finite 2D array")
    return np.clip(arr, 0.0, 1.0)


def _normalize_for_hist(array: np.ndarray, log_scale: bool = False) -> np.ndarray:
    """Map an arbitrary finite 2D array into [0, 1] for 8-bit statistical metrics."""
    arr = np.asarray(array, dtype=np.float64)
    if log_scale:
        arr = np.log1p(np.maximum(arr, 0.0))
    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _to_uint8(unit_image: np.ndarray) -> np.ndarray:
    return np.rint(_as_unit_float(unit_image) * 255.0).astype(np.uint8)


def shannon_entropy(image: np.ndarray) -> float:
    """Compute 8-bit Shannon entropy in bits (0 for constant, 8.0 for uniform)."""
    quantized = _to_uint8(image)
    counts = np.bincount(quantized.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / quantized.size
    return float(-np.sum(probs * np.log2(probs)))


def _pair_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def adjacent_correlation(image: np.ndarray) -> dict[str, float]:
    """Compute horizontal, vertical, and diagonal adjacent-pixel correlations."""
    arr = _as_unit_float(image)
    if min(arr.shape) < 2:
        raise ValueError("Expected at least a 2x2 image for adjacent correlation")
    return {
        "horizontal": _pair_corr(arr[:, :-1], arr[:, 1:]),
        "vertical": _pair_corr(arr[:-1, :], arr[1:, :]),
        "diagonal": _pair_corr(arr[:-1, :-1], arr[1:, 1:]),
    }


def npcr_uaci(cipher_a: np.ndarray, cipher_b: np.ndarray) -> dict[str, float]:
    """Compute NPCR (%) and UACI (%) on 8-bit quantized [0, 1] arrays."""
    qa = _to_uint8(cipher_a).astype(np.int32)
    qb = _to_uint8(cipher_b).astype(np.int32)
    if qa.shape != qb.shape:
        raise ValueError("Ciphertext shapes must match for NPCR/UACI")
    diff = np.abs(qa - qb)
    npcr = 100.0 * float(np.mean(diff > 0))
    uaci = 100.0 * float(np.mean(diff / 255.0))
    return {"npcr_pct": npcr, "uaci_pct": uaci}


def key_space_summary(height: int, width: int, phase_bits: int = 8, seed_bits: int = 32) -> dict:
    """Compare theoretical phase-mask key space vs. actual RandomState seed space."""
    pixels = height * width
    return {
        "implementation_seed_bits": seed_bits,
        "implementation_key_count": 2**seed_bits,
        "implementation_brute_forceable": seed_bits < 64,
        "theoretical_phase_mask_bits": pixels * phase_bits,
        "phase_bits_per_pixel": phase_bits,
        "pixels": pixels,
        "note": (
            "The simulation passes a 32-bit integer seed to numpy.random.RandomState "
            "(2^32 states, trivially searchable). Even with a full random phase mask, "
            "the U-Net decryption model receives only the autocorrelation and has no key input."
        ),
    }


def _finite_stats(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    return {
        "finite_count": int(valid.size),
        "mean": float(valid.mean()) if valid.size else None,
        "sample_sd": float(valid.std(ddof=1)) if valid.size > 1 else None,
    }


def _predict(model: torch.nn.Module, autocorr: np.ndarray, device: torch.device) -> np.ndarray:
    inp = torch.from_numpy(autocorr.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        pred = model(inp)[0, 0].cpu().numpy()
    return np.clip(pred, 0.0, 1.0)


def evaluate_key_sensitivity(
    model: torch.nn.Module,
    untrained_model: torch.nn.Module | None,
    images: list[np.ndarray],
    true_seed: int,
    alt_seeds: list[int],
    device: torch.device,
    num_shifts: int = 3,
    shift_pixels: int = 2,
    event_threshold: float = 0.2,
) -> tuple[list[dict], dict]:
    """Compare right-seed vs. multiple alternate-seed reconstructions and baselines."""
    if not images or not alt_seeds:
        raise ValueError("Provide at least one image and one alternate seed")

    model.eval()
    if untrained_model is not None:
        untrained_model.eval()

    rows: list[dict] = []
    buckets: dict[str, dict[str, list[float]]] = {
        "trained_true_seed": {"pcc": [], "ssim": [], "psnr_db": []},
        "trained_alt_seeds": {"pcc": [], "ssim": [], "psnr_db": []},
        "untrained_baseline": {"pcc": [], "ssim": [], "psnr_db": []},
        "raw_autocorr_baseline": {"pcc": [], "ssim": [], "psnr_db": []},
    }
    paired_deltas: list[float] = []

    for img_idx, image in enumerate(images):
        ref = _as_unit_float(image)
        true_corr, _ = encrypt_image(
            ref, key_seed=true_seed, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )
        true_dec = _predict(model, true_corr, device)
        true_metrics = score(ref, true_dec)
        rows.append({"image_idx": img_idx, "condition": "trained_true_seed", "seed": true_seed, **true_metrics})
        for k in ("pcc", "ssim", "psnr_db"):
            buckets["trained_true_seed"][k].append(true_metrics[k])

        raw_metrics = score(ref, _as_unit_float(true_corr))
        rows.append({"image_idx": img_idx, "condition": "raw_autocorr_baseline", "seed": true_seed, **raw_metrics})
        for k in ("pcc", "ssim", "psnr_db"):
            buckets["raw_autocorr_baseline"][k].append(raw_metrics[k])

        if untrained_model is not None:
            untr_dec = _predict(untrained_model, true_corr, device)
            untr_metrics = score(ref, untr_dec)
            rows.append({"image_idx": img_idx, "condition": "untrained_baseline", "seed": true_seed, **untr_metrics})
            for k in ("pcc", "ssim", "psnr_db"):
                buckets["untrained_baseline"][k].append(untr_metrics[k])

        alt_pccs = []
        for alt_seed in alt_seeds:
            alt_corr, _ = encrypt_image(
                ref, key_seed=alt_seed, num_shifts=num_shifts,
                shift_pixels=shift_pixels, event_threshold=event_threshold,
            )
            alt_dec = _predict(model, alt_corr, device)
            alt_metrics = score(ref, alt_dec)
            rows.append({"image_idx": img_idx, "condition": "trained_alt_seeds", "seed": alt_seed, **alt_metrics})
            for k in ("pcc", "ssim", "psnr_db"):
                buckets["trained_alt_seeds"][k].append(alt_metrics[k])
            if math.isfinite(alt_metrics["pcc"]):
                alt_pccs.append(alt_metrics["pcc"])

        if math.isfinite(true_metrics["pcc"]) and alt_pccs:
            paired_deltas.append(true_metrics["pcc"] - float(np.mean(alt_pccs)))

    summary = {
        name: {metric: _finite_stats(vals) for metric, vals in metric_map.items()}
        for name, metric_map in buckets.items()
    }
    summary["paired_delta_pcc_true_minus_alt"] = _finite_stats(paired_deltas)
    return rows, summary


def evaluate_ciphertext_metrics(
    images: list[np.ndarray],
    key_seed: int = 42,
    num_shifts: int = 3,
    shift_pixels: int = 2,
    event_threshold: float = 0.2,
) -> tuple[list[dict], dict]:
    """Measure entropy, adjacent correlations, and NPCR/UACI across pipeline stages."""
    rows: list[dict] = []
    agg: dict[str, list[float]] = {}

    def record(key: str, val: float) -> None:
        agg.setdefault(key, []).append(val)

    for img_idx, image in enumerate(images):
        ref = _as_unit_float(image)
        autocorr, inter = encrypt_image(
            ref, key_seed=key_seed, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )
        speckle_norm = _normalize_for_hist(inter["speckle"], log_scale=True)
        events_norm = _normalize_for_hist(inter["accumulated_events"], log_scale=False)

        # Key sensitivity (same plaintext, seed vs. seed + 1)
        autocorr_alt, _ = encrypt_image(
            ref, key_seed=key_seed + 1, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )
        key_sens = npcr_uaci(autocorr, autocorr_alt)

        # Plaintext avalanche (flip 1 center pixel, same seed)
        flipped = ref.copy()
        cy, cx = flipped.shape[0] // 2, flipped.shape[1] // 2
        flipped[cy, cx] = 0.0 if flipped[cy, cx] >= 0.5 else 1.0
        autocorr_flip, _ = encrypt_image(
            flipped, key_seed=key_seed, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )
        plain_sens = npcr_uaci(autocorr, autocorr_flip)

        row: dict = {"image_idx": img_idx}
        for stage_name, stage_arr in (
            ("plaintext", ref),
            ("speckle_log", speckle_norm),
            ("events", events_norm),
            ("autocorrelation", autocorr),
        ):
            ent = shannon_entropy(stage_arr)
            corr = adjacent_correlation(stage_arr)
            row[f"{stage_name}_entropy"] = ent
            row[f"{stage_name}_corr_h"] = corr["horizontal"]
            row[f"{stage_name}_corr_v"] = corr["vertical"]
            row[f"{stage_name}_corr_d"] = corr["diagonal"]
            record(f"{stage_name}_entropy", ent)
            record(f"{stage_name}_corr_h", corr["horizontal"])
            record(f"{stage_name}_corr_v", corr["vertical"])
            record(f"{stage_name}_corr_d", corr["diagonal"])

        row["key_change_npcr_pct"] = key_sens["npcr_pct"]
        row["key_change_uaci_pct"] = key_sens["uaci_pct"]
        row["plaintext_1px_npcr_pct"] = plain_sens["npcr_pct"]
        row["plaintext_1px_uaci_pct"] = plain_sens["uaci_pct"]
        record("key_change_npcr_pct", key_sens["npcr_pct"])
        record("key_change_uaci_pct", key_sens["uaci_pct"])
        record("plaintext_1px_npcr_pct", plain_sens["npcr_pct"])
        record("plaintext_1px_uaci_pct", plain_sens["uaci_pct"])
        rows.append(row)

    summary = {k: _finite_stats(v) for k, v in agg.items()}
    return rows, summary
