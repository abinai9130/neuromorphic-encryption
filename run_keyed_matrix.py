"""Multi-seed, multi-resolution KeyedUNet validation runner (ID security + OOD).

Trains ``KeyedUNet`` via ``train_keyed.py`` across resolutions and seeds, then
evaluates each ``best_model.pth`` checkpoint on:
  1. Held-out ID test split: true 256-bit key vs. 1-bit-flipped keys vs.
     random wrong 256-bit keys (plus untrained and raw autocorrelation baselines).
  2. OOD suites (``unseen_fonts`` and ``natural_grayscale``) with BOTH the true
     256-bit key and a deterministic 1-bit-flipped wrong key, checking whether
     behavioral key collapse holds out-of-distribution.

Aggregates mean ± sample SD (ddof=1) across seeds into JSON, CSV, Markdown,
and a comparison plot.

Usage:
    python run_keyed_matrix.py --sizes 32 --seeds 42 123 456 --epochs 25 --samples-per-image 2
    python run_keyed_matrix.py --sizes 128 --seeds 42 123 456 --epochs 18 --samples-per-image 1 --skip-existing
    python run_keyed_matrix.py --sizes 32 128 --seeds 42 123 456 --aggregate-only
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.unet import KeyedUNet
from utils.checkpoint import load_checkpoint, read_checkpoint
from utils.crypto import derive_key_bytes, derive_key_vector, flip_key_bit
from utils.dataset import NeuromorphicEncryptionDataset
from utils.evaluation import report, score
from utils.ood import build_default_ood_suites
from utils.security import evaluate_keyed_sensitivity
from utils.speckle_physics import encrypt_image


def _stat(values: Sequence[Optional[float]]) -> Dict:
    valid = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return {
        "n": int(valid.size),
        "mean": float(valid.mean()) if valid.size else None,
        "sample_sd": float(valid.std(ddof=1)) if valid.size > 1 else None,
        "min": float(valid.min()) if valid.size else None,
        "max": float(valid.max()) if valid.size else None,
    }


def _fmt_pm(st: Dict, decimals: int = 4) -> str:
    if st["mean"] is None:
        return "n/a"
    if st["sample_sd"] is None:
        return f"{st['mean']:.{decimals}f}"
    return f"{st['mean']:.{decimals}f} ± {st['sample_sd']:.{decimals}f}"


def _read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_keyed_ood_suite(
    model: KeyedUNet,
    images: Sequence[np.ndarray],
    names: Sequence[str],
    image_size: int,
    master_key: bytes,
    output_dir: Path,
    suite_name: str,
    seed: int,
    use_wrong_key: bool,
    device: torch.device,
) -> Dict:
    """Evaluate a KeyedUNet on one OOD suite using either true or 1-bit-flipped key."""
    key_used = flip_key_bit(master_key, seed % 256) if use_wrong_key else master_key
    key_vec = derive_key_vector(key_used, dim=model.key_dim)
    kv_tensor = torch.from_numpy(key_vec).unsqueeze(0).to(device)

    model.eval()
    rows: List[Dict] = []
    with torch.inference_mode():
        for idx, (img, name) in enumerate(zip(images, names, strict=True)):
            rng = np.random.default_rng((seed, 99, idx))
            num_shifts = int(rng.integers(2, 5))
            shift_pixels = int(rng.integers(1, 4))
            sample_key = master_key + idx.to_bytes(4, "big")
            ac, _ = encrypt_image(
                img.astype(np.float64),
                key_bytes=sample_key,
                num_shifts=num_shifts,
                shift_pixels=shift_pixels,
            )
            xb = torch.from_numpy(ac.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
            pred = np.clip(model(xb, kv_tensor)[0, 0].cpu().numpy(), 0.0, 1.0)
            metrics = score(img, pred)
            rows.append(
                {
                    "sample": idx,
                    "name": name,
                    "key_mode": "1bit_flipped" if use_wrong_key else "true_key",
                    "num_shifts": num_shifts,
                    **metrics,
                }
            )

    return report(
        rows,
        output_dir,
        suite=suite_name,
        key_mode="1bit_flipped" if use_wrong_key else "true_key",
        image_size=image_size,
        sources=len(images),
        seed=seed,
    )


def _run_seed(
    size: int,
    seed: int,
    epochs: int,
    samples_per_image: int,
    batch_size: int,
    lr: float,
    wrong_weight: float,
    secret_key: str,
    num_wrong_keys: int,
    output_dir: Path,
    skip_existing: bool,
    device: torch.device,
) -> None:
    run_dir = output_dir / "runs" / f"sz{size}_s{seed}"
    ckpt_dir = output_dir / "checkpoints" / f"sz{size}_s{seed}"
    best_ckpt = ckpt_dir / "best_model.pth"
    sec_json = run_dir / "security_summary.json"
    master_key = derive_key_bytes(secret_key)

    if not (skip_existing and best_ckpt.is_file()):
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "train_keyed.py",
            "--image_size", str(size),
            "--epochs", str(epochs),
            "--batch_size", str(batch_size),
            "--lr", str(lr),
            "--samples_per_image", str(samples_per_image),
            "--wrong_weight", str(wrong_weight),
            "--secret_key", secret_key,
            "--seed", str(seed),
            "--save_dir", str(run_dir),
            "--checkpoint_dir", str(ckpt_dir),
        ]
        print(f"\n[RUN train_keyed] size={size} seed={seed} epochs={epochs} samples/img={samples_per_image}")
        t0 = time.time()
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        (run_dir / "timing.json").write_text(
            json.dumps({"train_seconds": elapsed}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[DONE train_keyed] size={size} seed={seed} in {elapsed:.1f}s")
    else:
        print(f"[SKIP train_keyed] size={size} seed={seed} (found {best_ckpt})")

    model: Optional[KeyedUNet] = None

    def get_model() -> KeyedUNet:
        nonlocal model
        if model is None:
            raw = read_checkpoint(best_ckpt)
            model = KeyedUNet(
                in_channels=1,
                out_channels=1,
                features=[32, 64, 128, 256],
                key_dim=int(raw.get("key_dim", 64)),
                key_embed_dim=int(raw.get("key_embed_dim", 128)),
            )
            load_checkpoint(best_ckpt, model, fallback_size=size)
            model.to(device).eval()
        return model

    # 1. Held-out ID security evaluation (true vs. 1-bit-flipped vs. random wrong)
    if not (skip_existing and sec_json.is_file()):
        m = get_model()
        torch.manual_seed(0)
        untrained = KeyedUNet(
            in_channels=1, out_channels=1, features=[32, 64, 128, 256],
            key_dim=m.key_dim, key_embed_dim=m.key_embed_dim,
        ).to(device).eval()

        ds = NeuromorphicEncryptionDataset(image_size=size, samples_per_image=1, seed=seed)
        _, _, test_split = ds.split()
        images = test_split.images[:5]

        print(f"[RUN keyed_sec] size={size} seed={seed} (n={len(images)} sources, {num_wrong_keys} wrong keys each)")
        rows, key_summary = evaluate_keyed_sensitivity(
            model=m,
            untrained_model=untrained,
            images=images,
            master_key=master_key,
            num_wrong_keys=num_wrong_keys,
            device=device,
            rng_seed=seed,
        )
        with (run_dir / "key_sensitivity.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        sec_json.write_text(json.dumps(key_summary, indent=2) + "\n", encoding="utf-8")
    else:
        print(f"[SKIP keyed_sec] size={size} seed={seed}")

    # 2. OOD evaluation under BOTH true 256-bit key and 1-bit-flipped wrong key
    suites = build_default_ood_suites(image_size=size)
    for suite_name, (images, names) in suites.items():
        for use_wrong, label in ((False, "true_key"), (True, "1bit_wrong")):
            out_dir = run_dir / "ood" / f"{suite_name}_{label}"
            if skip_existing and (out_dir / "summary.json").is_file():
                print(f"[SKIP ood] size={size} seed={seed} {suite_name}/{label}")
                continue
            print(f"[RUN ood]  size={size} seed={seed} {suite_name}/{label} (n={len(images)})")
            _evaluate_keyed_ood_suite(
                model=get_model(),
                images=images,
                names=names,
                image_size=size,
                master_key=master_key,
                output_dir=out_dir,
                suite_name=suite_name,
                seed=seed,
                use_wrong_key=use_wrong,
                device=device,
            )


def _plot_keyed_matrix(summary: Dict, output_path: Path) -> None:
    by_res = summary["by_resolution"]
    resolutions = sorted(by_res.keys(), key=lambda k: int(k))
    if not resolutions:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: Held-out ID Key Sensitivity across resolutions (mean ± SD across seeds)
    id_conds = [
        ("trained_true_key", "True\n256-bit Key", "#0f766e"),
        ("trained_1bit_flipped_keys", "1-bit\nFlipped", "#dc2626"),
        ("trained_random_wrong_keys", "Random\nWrong", "#ea580c"),
        ("untrained_baseline", "Untrained\nKeyedUNet", "#64748b"),
    ]
    x = np.arange(len(resolutions))
    w = 0.19
    for i, (key, label, color) in enumerate(id_conds):
        means = [by_res[r]["id_security"][key]["pcc"]["mean"] or 0.0 for r in resolutions]
        sds = [by_res[r]["id_security"][key]["pcc"]["sample_sd"] or 0.0 for r in resolutions]
        axes[0].bar(x + (i - 1.5) * w, means, width=w * 0.92, yerr=sds, capsize=3, color=color, label=label)
    axes[0].axhline(0.0, color="#1e293b", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r}×{r}" for r in resolutions])
    axes[0].set_ylim(-0.35, 1.0)
    axes[0].set_ylabel("Mean PCC across seeds (± SD)")
    axes[0].set_title("Held-out ID: True vs. Wrong 256-bit Keys", fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: OOD true key vs. 1-bit-flipped wrong key
    ood_conds = [
        ("unseen_fonts_true_key", "Fonts (True)", "#0f766e"),
        ("unseen_fonts_1bit_wrong", "Fonts (1-bit Wrong)", "#dc2626"),
        ("natural_grayscale_true_key", "Natural (True)", "#475569"),
        ("natural_grayscale_1bit_wrong", "Natural (1-bit Wrong)", "#94a3b8"),
    ]
    for i, (key, label, color) in enumerate(ood_conds):
        means = [by_res[r]["ood"].get(key, {}).get("pcc", {}).get("mean") or 0.0 for r in resolutions]
        sds = [by_res[r]["ood"].get(key, {}).get("pcc", {}).get("sample_sd") or 0.0 for r in resolutions]
        axes[1].bar(x + (i - 1.5) * w, means, width=w * 0.92, yerr=sds, capsize=3, color=color, label=label)
    axes[1].axhline(0.0, color="#1e293b", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{r}×{r}" for r in resolutions])
    axes[1].set_ylim(-0.35, 1.0)
    axes[1].set_ylabel("Mean PCC across seeds (± SD)")
    axes[1].set_title("OOD: True vs. 1-bit-Flipped Keys", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Multi-Seed KeyedUNet Validation (256-bit FiLM, n=3 seeds per resolution)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def aggregate_keyed_matrix(
    output_dir: Path,
    sizes: Sequence[int],
    seeds: Sequence[int],
    metadata: Optional[Dict] = None,
) -> Dict:
    """Aggregate per-seed KeyedUNet security and OOD JSON files into mean ± SD."""
    runs_root = output_dir / "runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    by_resolution: Dict[str, Dict] = {}
    csv_rows: List[Dict] = []

    id_keys = (
        "trained_true_key",
        "trained_1bit_flipped_keys",
        "trained_random_wrong_keys",
        "untrained_baseline",
        "raw_autocorr_baseline",
    )
    delta_keys = (
        "paired_delta_pcc_true_minus_1bit_flip",
        "paired_delta_pcc_true_minus_random_wrong",
    )
    ood_keys = (
        "unseen_fonts_true_key",
        "unseen_fonts_1bit_wrong",
        "natural_grayscale_true_key",
        "natural_grayscale_1bit_wrong",
    )

    for size in sizes:
        id_buckets: Dict[str, Dict[str, List[Optional[float]]]] = {
            k: {"pcc": [], "ssim": [], "psnr_db": []} for k in id_keys
        }
        delta_buckets: Dict[str, List[Optional[float]]] = {k: [] for k in delta_keys}
        ood_buckets: Dict[str, Dict[str, List[Optional[float]]]] = {
            k: {"pcc": [], "ssim": [], "psnr_db": []} for k in ood_keys
        }
        train_secs: List[Optional[float]] = []
        best_vals: List[Optional[float]] = []

        for seed in seeds:
            run_dir = runs_root / f"sz{size}_s{seed}"
            timing = run_dir / "timing.json"
            if timing.is_file():
                train_secs.append(_read_json(timing).get("train_seconds"))
            hist = run_dir / "history.json"
            if hist.is_file():
                hdata = _read_json(hist)
                if hdata:
                    best_vals.append(min(row["val_loss"] for row in hdata))

            sec_path = run_dir / "security_summary.json"
            if sec_path.is_file():
                sec = _read_json(sec_path)
                for k in id_keys:
                    if k in sec:
                        for m in ("pcc", "ssim", "psnr_db"):
                            id_buckets[k][m].append(sec[k][m]["mean"])
                        csv_rows.append(
                            {
                                "image_size": size,
                                "seed": seed,
                                "group": "id_security",
                                "condition": k,
                                "pcc": sec[k]["pcc"]["mean"],
                                "ssim": sec[k]["ssim"]["mean"],
                                "psnr_db": sec[k]["psnr_db"]["mean"],
                            }
                        )
                for dk in delta_keys:
                    if dk in sec:
                        delta_buckets[dk].append(sec[dk]["mean"])

            for ok in ood_keys:
                opath = run_dir / "ood" / ok / "summary.json"
                if opath.is_file():
                    odata = _read_json(opath)
                    for m in ("pcc", "ssim", "psnr_db"):
                        ood_buckets[ok][m].append(odata[m]["mean"])
                    csv_rows.append(
                        {
                            "image_size": size,
                            "seed": seed,
                            "group": "ood",
                            "condition": ok,
                            "pcc": odata["pcc"]["mean"],
                            "ssim": odata["ssim"]["mean"],
                            "psnr_db": odata["psnr_db"]["mean"],
                        }
                    )

        ood_summary = {
            k: {m: _stat(vals) for m, vals in mmap.items()}
            for k, mmap in ood_buckets.items()
            if mmap["pcc"]
        }
        # Paired OOD ΔPCC (true key − 1-bit-flipped wrong key) across seeds
        ood_deltas = {}
        for suite in ("unseen_fonts", "natural_grayscale"):
            t_list = ood_buckets[f"{suite}_true_key"]["pcc"]
            w_list = ood_buckets[f"{suite}_1bit_wrong"]["pcc"]
            if len(t_list) == len(w_list) and t_list:
                ood_deltas[f"{suite}_delta_pcc_true_minus_1bit"] = _stat(
                    [t - w for t, w in zip(t_list, w_list) if t is not None and w is not None]
                )

        by_resolution[str(size)] = {
            "image_size": size,
            "seeds": list(seeds),
            "train_seconds": _stat(train_secs),
            "best_val_loss": _stat(best_vals),
            "id_security": {k: {m: _stat(v) for m, v in mm.items()} for k, mm in id_buckets.items()},
            "paired_deltas": {k: _stat(v) for k, v in delta_buckets.items()},
            "ood": ood_summary,
            "ood_deltas": ood_deltas,
        }

    summary = {"metadata": metadata or {}, "by_resolution": by_resolution}
    (output_dir / "matrix_keyed_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if csv_rows:
        with (output_dir / "matrix_keyed_runs.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    lines = [
        "| Resolution | Group | Condition | Seeds | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for rkey in sorted(by_resolution.keys(), key=lambda k: int(k)):
        entry = by_resolution[rkey]
        for k in id_keys:
            st = entry["id_security"][k]
            if st["pcc"]["n"] == 0:
                continue
            lines.append(
                f"| {rkey}×{rkey} | ID | `{k}` | {st['pcc']['n']} | "
                f"{_fmt_pm(st['pcc'])} | {_fmt_pm(st['ssim'])} | {_fmt_pm(st['psnr_db'], 2)} |"
            )
        for dk in delta_keys:
            st = entry["paired_deltas"][dk]
            if st["n"] == 0:
                continue
            lines.append(f"| {rkey}×{rkey} | ID Δ | `{dk}` | {st['n']} | **{_fmt_pm(st)}** | — | — |")
        for ok in ood_keys:
            if ok not in entry["ood"]:
                continue
            st = entry["ood"][ok]
            lines.append(
                f"| {rkey}×{rkey} | OOD | `{ok}` | {st['pcc']['n']} | "
                f"{_fmt_pm(st['pcc'])} | {_fmt_pm(st['ssim'])} | {_fmt_pm(st['psnr_db'], 2)} |"
            )
        for dk, st in entry["ood_deltas"].items():
            lines.append(f"| {rkey}×{rkey} | OOD Δ | `{dk}` | {st['n']} | **{_fmt_pm(st)}** | — | — |")
    (output_dir / "matrix_keyed_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _plot_keyed_matrix(summary, output_dir / "matrix_keyed_comparison.png")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples-per-image", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wrong-weight", type=float, default=1.5)
    parser.add_argument("--num-wrong-keys", type=int, default=10)
    parser.add_argument("--secret-key", type=str, default="neuromorphic-research-demo-key")
    parser.add_argument("--output", type=Path, default=Path("outputs/matrix_keyed"))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"KeyedUNet matrix device: {device} | torch={torch.__version__} | cpus={os.cpu_count()}")
    if not args.aggregate_only:
        for size in args.sizes:
            for seed in args.seeds:
                _run_seed(
                    size=size,
                    seed=seed,
                    epochs=args.epochs,
                    samples_per_image=args.samples_per_image,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    wrong_weight=args.wrong_weight,
                    secret_key=args.secret_key,
                    num_wrong_keys=args.num_wrong_keys,
                    output_dir=args.output,
                    skip_existing=args.skip_existing,
                    device=device,
                )

    metadata = {
        "device": str(device),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "seeds": list(args.seeds),
        "sizes": list(args.sizes),
        "wrong_weight": args.wrong_weight,
        "num_wrong_keys": args.num_wrong_keys,
    }
    aggregate_keyed_matrix(args.output, args.sizes, args.seeds, metadata=metadata)
    print("\n=== KeyedUNet Matrix Summary ===")
    print((args.output / "matrix_keyed_summary.md").read_text(encoding="utf-8"))
    print(f"Saved: {args.output / 'matrix_keyed_summary.json'}")
    print(f"Saved: {args.output / 'matrix_keyed_comparison.png'}")


if __name__ == "__main__":
    main()
