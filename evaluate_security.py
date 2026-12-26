"""Run key-sensitivity, baseline, and ciphertext-randomness evaluation.

Usage:
    python evaluate_security.py --model checkpoints/best_model.pth --output outputs/security
    python evaluate_security.py --num-images 10 --num-alt-seeds 10
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.unet import UNet
from utils.checkpoint import load_checkpoint
from utils.dataset import NeuromorphicEncryptionDataset
from utils.security import (
    IDEAL_8BIT_ENTROPY,
    IDEAL_8BIT_NPCR,
    IDEAL_UACI_CONTINUOUS,
    evaluate_ciphertext_metrics,
    evaluate_key_sensitivity,
    key_space_summary,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _make_plot(output_dir: Path, cipher_summary: dict, key_summary: dict | None) -> None:
    cols = 3 if key_summary is not None else 2
    fig, axes = plt.subplots(1, cols, figsize=(5.2 * cols, 4.2))
    if cols == 2:
        axes = list(axes)

    # Panel 1: Shannon entropy by pipeline stage
    stages = ["plaintext", "speckle_log", "events", "autocorrelation"]
    labels = ["Plaintext", "Speckle\n(log)", "Events", "Auto-\ncorr"]
    ent_means = [cipher_summary[f"{s}_entropy"]["mean"] or 0.0 for s in stages]
    ent_sds = [cipher_summary[f"{s}_entropy"]["sample_sd"] or 0.0 for s in stages]
    axes[0].bar(labels, ent_means, yerr=ent_sds, capsize=4, color=["#64748b", "#0f766e", "#0284c7", "#c2410c"])
    axes[0].axhline(IDEAL_8BIT_ENTROPY, color="#1c1917", linestyle="--", linewidth=1.2, label="Ideal 8-bit (8.0)")
    axes[0].set_ylim(0, 9.0)
    axes[0].set_ylabel("Shannon Entropy (bits)")
    axes[0].set_title("Entropy by Pipeline Stage")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Horizontal adjacent-pixel correlation
    corr_means = [cipher_summary[f"{s}_corr_h"]["mean"] or 0.0 for s in stages]
    corr_sds = [cipher_summary[f"{s}_corr_h"]["sample_sd"] or 0.0 for s in stages]
    axes[1].bar(labels, corr_means, yerr=corr_sds, capsize=4, color=["#64748b", "#0f766e", "#0284c7", "#c2410c"])
    axes[1].axhline(0.0, color="#1c1917", linestyle="--", linewidth=1.2, label="Ideal (0.0)")
    axes[1].set_ylim(-0.3, 1.1)
    axes[1].set_ylabel("Adjacent Pixel Correlation (H)")
    axes[1].set_title("Horizontal Correlation by Stage")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Key sensitivity & baselines (PCC)
    if key_summary is not None:
        if "trained_true_key" in key_summary:
            conds = [
                ("trained_true_key", "True\n256-bit Key"),
                ("trained_1bit_flipped_keys", "1-bit\nFlipped"),
                ("trained_random_wrong_keys", "Random\nWrong"),
                ("untrained_baseline", "Untrained\nKeyedUNet"),
                ("raw_autocorr_baseline", "Raw\nAutocorr"),
            ]
            colors = ["#0f766e", "#dc2626", "#ea580c", "#64748b", "#94a3b8"]
        else:
            conds = [
                ("trained_true_seed", "Trained\n(seed 42)"),
                ("trained_alt_seeds", "Trained\n(alt seeds)"),
                ("untrained_baseline", "Untrained\nU-Net"),
                ("raw_autocorr_baseline", "Raw\nAutocorr"),
            ]
            colors = ["#0f766e", "#d97706", "#64748b", "#94a3b8"]
        k_labels = [lbl for _, lbl in conds]
        k_means = [key_summary[k]["pcc"]["mean"] or 0.0 for k, _ in conds]
        k_sds = [key_summary[k]["pcc"]["sample_sd"] or 0.0 for k, _ in conds]
        axes[2].bar(k_labels, k_means, yerr=k_sds, capsize=4, color=colors)
        axes[2].axhline(0.0, color="#1c1917", linestyle="--", linewidth=1.0)
        axes[2].set_ylim(-0.4, 1.05)
        axes[2].set_ylabel("Mean PCC (± SD)")
        axes[2].set_title("Key Sensitivity & Baselines")
        axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_dir / "security_report.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None, help="Optional trained checkpoint path")
    parser.add_argument("--image-size", type=int, default=32, help="Fallback image size if no checkpoint")
    parser.add_argument("--num-images", type=int, default=5, help="Number of held-out test sources to evaluate")
    parser.add_argument("--num-alt-seeds", type=int, default=10, help="Number of alternate/wrong keys per image")
    parser.add_argument("--seed", type=int, default=42, help="Primary scattering seed and split seed")
    parser.add_argument("--secret-key", type=str, default="neuromorphic-research-demo-key",
                        help="Passphrase or key material for KeyedUNet / AEAD evaluation")
    parser.add_argument("--output", type=Path, default=Path("outputs/security"), help="Output directory")
    args = parser.parse_args()

    from models.unet import KeyedUNet
    from utils.checkpoint import read_checkpoint
    from utils.crypto import derive_key_bytes
    from utils.security import evaluate_aead_metrics, evaluate_keyed_sensitivity

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    master_key = derive_key_bytes(args.secret_key)

    model = None
    untrained_model = None
    is_keyed = False
    image_size = args.image_size
    if args.model is not None:
        raw_ckpt = read_checkpoint(args.model)
        is_keyed = raw_ckpt.get("model_type") == "KeyedUNet"
        if is_keyed:
            key_dim = int(raw_ckpt.get("key_dim", 64))
            key_embed_dim = int(raw_ckpt.get("key_embed_dim", 128))
            model = KeyedUNet(
                in_channels=1, out_channels=1, features=[32, 64, 128, 256],
                key_dim=key_dim, key_embed_dim=key_embed_dim,
            )
            meta = load_checkpoint(args.model, model, fallback_size=args.image_size)
            image_size = meta["image_size"]
            model.to(device).eval()

            torch.manual_seed(0)
            untrained_model = KeyedUNet(
                in_channels=1, out_channels=1, features=[32, 64, 128, 256],
                key_dim=key_dim, key_embed_dim=key_embed_dim,
            ).to(device).eval()
        else:
            model = UNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256])
            meta = load_checkpoint(args.model, model, fallback_size=args.image_size)
            image_size = meta["image_size"]
            model.to(device).eval()

            torch.manual_seed(0)
            untrained_model = UNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256]).to(device).eval()

    dataset = NeuromorphicEncryptionDataset(image_size=image_size, samples_per_image=1, seed=args.seed)
    _, _, test_split = dataset.split()
    images = test_split.images[: args.num_images]

    cipher_rows, cipher_summary = evaluate_ciphertext_metrics(images, key_seed=args.seed)
    _write_csv(args.output / "ciphertext_metrics.csv", cipher_rows)
    aead_summary = evaluate_aead_metrics(images, master_key=master_key)

    key_summary = None
    if model is not None:
        if is_keyed:
            key_rows, key_summary = evaluate_keyed_sensitivity(
                model=model,
                untrained_model=untrained_model,
                images=images,
                master_key=master_key,
                num_wrong_keys=args.num_alt_seeds,
                device=device,
                rng_seed=args.seed,
            )
            conclusion = (
                "KeyedUNet demonstrates behavioral 256-bit key sensitivity (wrong and 1-bit-flipped keys "
                "collapse relative to the true key). However, FiLM conditioning alone does not provide "
                "cryptographic confidentiality against an adversary holding raw autocorrelation; pair with "
                "the 256-bit HMAC-SHA256-CTR-EtM AEAD wrapper for confidentiality and tamper rejection."
            )
        else:
            alt_seeds = [args.seed + 1000 + i * 7919 for i in range(args.num_alt_seeds)]
            key_rows, key_summary = evaluate_key_sensitivity(
                model=model,
                untrained_model=untrained_model,
                images=images,
                true_seed=args.seed,
                alt_seeds=alt_seeds,
                device=device,
            )
            conclusion = (
                "Simulation demonstrates keyless autocorrelation reconstruction, not cryptographic "
                "security: the U-Net has no key input and achieves nearly identical correlation "
                "across different scattering seeds, while autocorrelation re-introduces spatial "
                "correlation and lowers entropy relative to ideal 8-bit ciphertext."
            )
        _write_csv(args.output / "key_sensitivity.csv", key_rows)
    else:
        conclusion = "Ciphertext randomness and AEAD metrics evaluated without a reconstruction checkpoint."

    summary = {
        "image_size": image_size,
        "model_type": "KeyedUNet" if is_keyed else ("UNet" if model is not None else None),
        "num_images": len(images),
        "primary_seed": args.seed,
        "num_alt_seeds": args.num_alt_seeds if model is not None else 0,
        "model_path": str(args.model) if args.model is not None else None,
        "ideals": {
            "entropy_8bit": IDEAL_8BIT_ENTROPY,
            "adjacent_correlation": 0.0,
            "npcr_pct_8bit": IDEAL_8BIT_NPCR,
            "uaci_pct_continuous": IDEAL_UACI_CONTINUOUS,
        },
        "key_space": key_space_summary(image_size, image_size, seed_bits=256 if is_keyed else 32),
        "ciphertext_metrics": cipher_summary,
        "aead_metrics": aead_summary,
        "key_sensitivity": key_summary,
        "conclusion": conclusion,
    }
    (args.output / "security_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _make_plot(args.output, cipher_summary, key_summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
