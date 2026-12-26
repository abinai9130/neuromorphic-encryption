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
    """Compare theoretical phase-mask key space vs. actual implementation key space."""
    pixels = height * width
    if seed_bits >= 128:
        note = (
            f"Uses a {seed_bits}-bit key (2^{seed_bits} states, infeasible to brute force) "
            "via HMAC-SHA256 + PCG64 phase generation and FiLM conditioning. Pair with "
            "HMAC-SHA256-CTR-EtM AEAD wrapping for cryptographic confidentiality."
        )
    else:
        note = (
            "The simulation passes a 32-bit integer seed to numpy.random.RandomState "
            "(2^32 states, trivially searchable). Even with a full random phase mask, "
            "the U-Net decryption model receives only the autocorrelation and has no key input."
        )
    return {
        "implementation_seed_bits": seed_bits,
        "implementation_key_count": 2**seed_bits if seed_bits <= 64 else f"2^{seed_bits}",
        "implementation_brute_forceable": seed_bits < 64,
        "theoretical_phase_mask_bits": pixels * phase_bits,
        "phase_bits_per_pixel": phase_bits,
        "pixels": pixels,
        "note": note,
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


def _predict_keyed(
    model: torch.nn.Module,
    autocorr: np.ndarray,
    key_vec: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    inp = torch.from_numpy(autocorr.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    kv = torch.from_numpy(key_vec.astype(np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        pred = model(inp, kv)[0, 0].cpu().numpy()
    return np.clip(pred, 0.0, 1.0)


def evaluate_keyed_sensitivity(
    model: torch.nn.Module,
    untrained_model: torch.nn.Module | None,
    images: list[np.ndarray],
    master_key: bytes,
    num_wrong_keys: int = 10,
    device: torch.device = torch.device("cpu"),
    num_shifts: int = 3,
    shift_pixels: int = 2,
    event_threshold: float = 0.2,
    rng_seed: int = 42,
) -> tuple[list[dict], dict]:
    """Compare right 256-bit key vs. 1-bit-flipped keys and random wrong keys on identical ciphertexts."""
    from utils.crypto import derive_key_vector, flip_key_bit

    if not images or num_wrong_keys < 1:
        raise ValueError("Provide at least one image and num_wrong_keys >= 1")

    model.eval()
    if untrained_model is not None:
        untrained_model.eval()

    rng = np.random.default_rng(rng_seed)
    key_dim = int(getattr(model, "key_dim", 64))
    true_vec = derive_key_vector(master_key, dim=key_dim)

    flipped_vecs = [
        (f"flip_bit_{b}", derive_key_vector(flip_key_bit(master_key, b), dim=key_dim))
        for b in np.linspace(0, 255, num_wrong_keys, dtype=int).tolist()
    ]
    random_vecs = []
    for i in range(num_wrong_keys):
        wk = rng.bytes(32)
        while wk == master_key:
            wk = rng.bytes(32)
        random_vecs.append((f"rand_key_{i}", derive_key_vector(wk, dim=key_dim)))

    rows: list[dict] = []
    buckets: dict[str, dict[str, list[float]]] = {
        "trained_true_key": {"pcc": [], "ssim": [], "psnr_db": []},
        "trained_1bit_flipped_keys": {"pcc": [], "ssim": [], "psnr_db": []},
        "trained_random_wrong_keys": {"pcc": [], "ssim": [], "psnr_db": []},
        "untrained_baseline": {"pcc": [], "ssim": [], "psnr_db": []},
        "raw_autocorr_baseline": {"pcc": [], "ssim": [], "psnr_db": []},
    }
    paired_delta_1bit: list[float] = []
    paired_delta_rand: list[float] = []

    for img_idx, image in enumerate(images):
        ref = _as_unit_float(image)
        sample_key = master_key + img_idx.to_bytes(4, "big")
        autocorr, _ = encrypt_image(
            ref, key_bytes=sample_key, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )

        # True 256-bit key
        true_dec = _predict_keyed(model, autocorr, true_vec, device)
        true_m = score(ref, true_dec)
        rows.append({"image_idx": img_idx, "condition": "trained_true_key", "key_label": "true_key", **true_m})
        for k in ("pcc", "ssim", "psnr_db"):
            buckets["trained_true_key"][k].append(true_m[k])

        # Raw autocorrelation baseline
        raw_m = score(ref, _as_unit_float(autocorr))
        rows.append({"image_idx": img_idx, "condition": "raw_autocorr_baseline", "key_label": "raw", **raw_m})
        for k in ("pcc", "ssim", "psnr_db"):
            buckets["raw_autocorr_baseline"][k].append(raw_m[k])

        # Untrained KeyedUNet baseline
        if untrained_model is not None:
            untr_dec = _predict_keyed(untrained_model, autocorr, true_vec, device)
            untr_m = score(ref, untr_dec)
            rows.append({"image_idx": img_idx, "condition": "untrained_baseline", "key_label": "untrained", **untr_m})
            for k in ("pcc", "ssim", "psnr_db"):
                buckets["untrained_baseline"][k].append(untr_m[k])

        # 1-bit-flipped hard-negative keys on the exact same autocorrelation
        flip_pccs = []
        for label, fvec in flipped_vecs:
            dec = _predict_keyed(model, autocorr, fvec, device)
            m = score(ref, dec)
            rows.append({"image_idx": img_idx, "condition": "trained_1bit_flipped_keys", "key_label": label, **m})
            for k in ("pcc", "ssim", "psnr_db"):
                buckets["trained_1bit_flipped_keys"][k].append(m[k])
            if math.isfinite(m["pcc"]):
                flip_pccs.append(m["pcc"])

        # Random 256-bit wrong keys on the exact same autocorrelation
        rand_pccs = []
        for label, rvec in random_vecs:
            dec = _predict_keyed(model, autocorr, rvec, device)
            m = score(ref, dec)
            rows.append({"image_idx": img_idx, "condition": "trained_random_wrong_keys", "key_label": label, **m})
            for k in ("pcc", "ssim", "psnr_db"):
                buckets["trained_random_wrong_keys"][k].append(m[k])
            if math.isfinite(m["pcc"]):
                rand_pccs.append(m["pcc"])

        if math.isfinite(true_m["pcc"]) and flip_pccs:
            paired_delta_1bit.append(true_m["pcc"] - float(np.mean(flip_pccs)))
        if math.isfinite(true_m["pcc"]) and rand_pccs:
            paired_delta_rand.append(true_m["pcc"] - float(np.mean(rand_pccs)))

    summary = {
        name: {metric: _finite_stats(vals) for metric, vals in metric_map.items()}
        for name, metric_map in buckets.items()
    }
    summary["paired_delta_pcc_true_minus_1bit_flip"] = _finite_stats(paired_delta_1bit)
    summary["paired_delta_pcc_true_minus_random_wrong"] = _finite_stats(paired_delta_rand)
    return rows, summary


def evaluate_aead_metrics(
    images: list[np.ndarray],
    master_key: bytes,
    num_shifts: int = 3,
    shift_pixels: int = 2,
    event_threshold: float = 0.2,
    num_auth_trials: int = 50,
) -> dict:
    """Measure entropy, adjacent correlation, NPCR/UACI, and tamper rejection of AEAD ciphertext."""
    from utils.crypto import decrypt_autocorrelation, encrypt_autocorrelation, flip_key_bit

    agg: dict[str, list[float]] = {}

    def record(key: str, val: float) -> None:
        agg.setdefault(key, []).append(val)

    wrong_key_rejected = 0
    tamper_rejected = 0
    total_auth_tests = 0
    rng = np.random.default_rng(12345)

    for img_idx, image in enumerate(images):
        ref = _as_unit_float(image)
        sample_key = master_key + img_idx.to_bytes(4, "big")
        autocorr, _ = encrypt_image(
            ref, key_bytes=sample_key, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )
        fixed_nonce = rng.bytes(16)
        pkg = encrypt_autocorrelation(autocorr, master_key, nonce=fixed_nonce)
        cimg = pkg["ciphertext_image"]

        ent = shannon_entropy(cimg)
        corr = adjacent_correlation(cimg)
        record("aead_entropy", ent)
        record("aead_corr_h", corr["horizontal"])
        record("aead_corr_v", corr["vertical"])
        record("aead_corr_d", corr["diagonal"])

        # 1-bit key change under identical plaintext + nonce
        pkg_flip_key = encrypt_autocorrelation(autocorr, flip_key_bit(master_key, img_idx % 256), nonce=fixed_nonce)
        ks = npcr_uaci(cimg, pkg_flip_key["ciphertext_image"])
        record("aead_1bit_key_npcr_pct", ks["npcr_pct"])
        record("aead_1bit_key_uaci_pct", ks["uaci_pct"])

        # 1-px plaintext flip under fresh random nonce (IND-CPA style)
        flipped_pt = ref.copy()
        cy, cx = flipped_pt.shape[0] // 2, flipped_pt.shape[1] // 2
        flipped_pt[cy, cx] = 0.0 if flipped_pt[cy, cx] >= 0.5 else 1.0
        ac_flip, _ = encrypt_image(
            flipped_pt, key_bytes=sample_key, num_shifts=num_shifts,
            shift_pixels=shift_pixels, event_threshold=event_threshold,
        )
        pkg_flip_pt = encrypt_autocorrelation(ac_flip, master_key)
        ps = npcr_uaci(cimg, pkg_flip_pt["ciphertext_image"])
        record("aead_plaintext_1px_fresh_nonce_npcr_pct", ps["npcr_pct"])
        record("aead_plaintext_1px_fresh_nonce_uaci_pct", ps["uaci_pct"])

        # Auth checks on first image (or spread across images)
        trials_here = max(1, num_auth_trials // max(len(images), 1))
        for t in range(trials_here):
            total_auth_tests += 1
            try:
                decrypt_autocorrelation(pkg, flip_key_bit(master_key, (img_idx * 17 + t) % 256))
            except ValueError:
                wrong_key_rejected += 1

            tampered = dict(pkg)
            ct = bytearray(pkg["ciphertext"])
            ct[t % len(ct)] ^= 1
            tampered["ciphertext"] = bytes(ct)
            try:
                decrypt_autocorrelation(tampered, master_key)
            except ValueError:
                tamper_rejected += 1

    return {
        "metrics": {k: _finite_stats(v) for k, v in agg.items()},
        "auth_checks": {
            "trials": total_auth_tests,
            "wrong_key_rejected": wrong_key_rejected,
            "tamper_rejected": tamper_rejected,
            "wrong_key_rejection_rate": wrong_key_rejected / max(total_auth_tests, 1),
            "tamper_rejection_rate": tamper_rejected / max(total_auth_tests, 1),
        },
        "algorithm": "HMAC-SHA256-CTR-EtM (256-bit key, 128-bit nonce)",
    }

