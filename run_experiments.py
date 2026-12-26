"""Multi-seed, multi-resolution experiment matrix runner with OOD evaluation.

Orchestrates reproducible ``train.py --evaluate-test`` runs across resolutions
and random seeds, evaluates each validation-selected ``best_model.pth`` on
out-of-distribution suites via ``utils/ood.py``, and aggregates mean ± sample
SD across seeds into CSV, JSON, Markdown, and comparison plots.

Examples:
    # Reproducible CPU matrix (32, 128, 256 × 3 seeds)
    python run_experiments.py --config examples/experiments/cpu_matrix.json

    # Full paper-scale GPU matrix (128, 256 × 5 seeds, 8 scattering modes)
    python run_experiments.py --config examples/experiments/gpu_paper_scale.json \
        --ood-dir data/mnist_png

    # Custom CLI invocation
    python run_experiments.py --sizes 64 128 --seeds 42 123 456 \
        --epochs 20 --samples-per-image 4 --output outputs/matrix
"""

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

from models.unet import UNet
from utils.checkpoint import load_checkpoint
from utils.ood import build_default_ood_suites, evaluate_ood_suite


SPLIT_LABELS = {
    "id_test": "Held-out ID test",
    "unseen_fonts": "OOD: Unseen fonts",
    "natural_grayscale": "OOD: Natural grayscale",
    "external_dir": "OOD: External dir",
}

SPLIT_COLORS = {
    "id_test": "#0f766e",
    "unseen_fonts": "#d97706",
    "natural_grayscale": "#475569",
    "external_dir": "#7c3aed",
}


def _stat_across_seeds(values: Sequence[Optional[float]]) -> Dict:
    valid = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return {
        "n": int(valid.size),
        "mean": float(valid.mean()) if valid.size else None,
        "sample_sd": float(valid.std(ddof=1)) if valid.size > 1 else None,
        "min": float(valid.min()) if valid.size else None,
        "max": float(valid.max()) if valid.size else None,
    }


def _fmt_pm(stat: Dict, decimals: int = 4) -> str:
    if stat["mean"] is None:
        return "n/a"
    if stat["sample_sd"] is None:
        return f"{stat['mean']:.{decimals}f}"
    return f"{stat['mean']:.{decimals}f} ± {stat['sample_sd']:.{decimals}f}"


def _read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_specs(args) -> List[Dict]:
    """Build per-resolution configuration specs from JSON preset and/or CLI."""
    preset: Dict = {}
    if args.config:
        preset = _read_json(Path(args.config))

    seeds = args.seeds if args.seeds is not None else preset.get("seeds", [42, 123, 456])
    defaults = {
        "epochs": args.epochs if args.epochs is not None else preset.get("epochs", 20),
        "batch_size": args.batch_size if args.batch_size is not None else preset.get("batch_size", 4),
        "lr": args.lr if args.lr is not None else preset.get("lr", 1e-3),
        "samples_per_image": (
            args.samples_per_image
            if args.samples_per_image is not None
            else preset.get("samples_per_image", 1)
        ),
        "patience": args.patience if args.patience is not None else preset.get("patience", 0),
        "min_delta": args.min_delta if args.min_delta is not None else preset.get("min_delta", 0.0),
        "dataset_mode": (
            args.dataset_mode
            if args.dataset_mode is not None
            else preset.get("dataset_mode", "synthetic")
        ),
    }

    if args.sizes is not None:
        specs = [{"image_size": s, **defaults} for s in args.sizes]
    elif "specs" in preset:
        specs = []
        for entry in preset["specs"]:
            merged = {**defaults, **entry}
            if args.epochs is not None:
                merged["epochs"] = args.epochs
            if args.samples_per_image is not None:
                merged["samples_per_image"] = args.samples_per_image
            if args.batch_size is not None:
                merged["batch_size"] = args.batch_size
            specs.append(merged)
    else:
        sizes = preset.get("sizes", [32, 128, 256])
        specs = [{"image_size": s, **defaults} for s in sizes]

    output = args.output if args.output is not None else preset.get("output", "outputs/matrix")
    ood_samples = (
        args.ood_samples_per_image
        if args.ood_samples_per_image is not None
        else preset.get("ood_samples_per_image", 1)
    )
    image_dir = args.image_dir if args.image_dir is not None else preset.get("image_dir")
    ood_dir = args.ood_dir if args.ood_dir is not None else preset.get("ood_dir")
    max_external = (
        args.max_external_images
        if args.max_external_images is not None
        else preset.get("max_external_images")
    )

    return [
        {
            "spec": spec,
            "seeds": list(seeds),
            "output": output,
            "ood_samples_per_image": ood_samples,
            "image_dir": image_dir,
            "ood_dir": ood_dir,
            "max_external_images": max_external,
        }
        for spec in specs
    ]


def _run_training(
    spec: Dict,
    seed: int,
    run_dir: Path,
    ckpt_dir: Path,
    image_dir: Optional[str],
    skip_existing: bool,
) -> float:
    """Invoke train.py --evaluate-test for one (resolution, seed) cell."""
    test_summary = run_dir / "test" / "summary.json"
    best_ckpt = ckpt_dir / "best_model.pth"
    if skip_existing and test_summary.is_file() and best_ckpt.is_file():
        print(f"[SKIP train] size={spec['image_size']} seed={seed} (found {test_summary})")
        return 0.0

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "train.py",
        "--image_size", str(spec["image_size"]),
        "--epochs", str(spec["epochs"]),
        "--batch_size", str(spec["batch_size"]),
        "--lr", str(spec["lr"]),
        "--samples_per_image", str(spec["samples_per_image"]),
        "--patience", str(spec["patience"]),
        "--min-delta", str(spec["min_delta"]),
        "--seed", str(seed),
        "--dataset_mode", str(spec.get("dataset_mode", "synthetic")),
        "--save_dir", str(run_dir),
        "--checkpoint_dir", str(ckpt_dir),
        "--evaluate-test",
    ]
    if image_dir:
        cmd.extend(["--image_dir", image_dir])

    print(f"\n[RUN train] size={spec['image_size']} seed={seed} epochs={spec['epochs']} "
          f"samples/img={spec['samples_per_image']}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    elapsed = time.time() - t0
    (run_dir / "timing.json").write_text(
        json.dumps({"train_seconds": elapsed}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE train] size={spec['image_size']} seed={seed} in {elapsed:.1f}s")
    return elapsed


def _run_ood(
    spec: Dict,
    seed: int,
    run_dir: Path,
    ckpt_dir: Path,
    suites: Dict,
    ood_samples_per_image: int,
    device: str,
    skip_existing: bool,
) -> None:
    """Evaluate best_model.pth on all configured OOD suites."""
    best_ckpt = ckpt_dir / "best_model.pth"
    model = None
    for suite_name, (images, names) in suites.items():
        suite_dir = run_dir / "ood" / suite_name
        summary_path = suite_dir / "summary.json"
        if skip_existing and summary_path.is_file():
            print(f"[SKIP ood]   size={spec['image_size']} seed={seed} suite={suite_name}")
            continue
        if model is None:
            model = UNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256]).to(device)
            load_checkpoint(best_ckpt, model)
        print(f"[RUN ood]    size={spec['image_size']} seed={seed} suite={suite_name} "
              f"(n={len(images)} × {ood_samples_per_image})")
        evaluate_ood_suite(
            model=model,
            images=images,
            names=names,
            image_size=spec["image_size"],
            output_dir=str(suite_dir),
            suite_name=suite_name,
            seed=seed,
            samples_per_image=ood_samples_per_image,
            device=device,
            batch_size=spec["batch_size"],
        )


def _plot_matrix(summary: Dict, runs_root: Path, output_path: Path) -> None:
    """Generate a 2-row summary figure: ID/OOD bars and val-loss curves."""
    by_res = summary["by_resolution"]
    resolutions = sorted(by_res.keys(), key=lambda k: int(k))
    if not resolutions:
        return

    splits = [
        s for s in ("id_test", "unseen_fonts", "natural_grayscale", "external_dir")
        if any(s in by_res[r]["splits"] for r in resolutions)
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    metrics = [
        ("pcc", "PCC (↑ higher is better)", (-0.12, 1.0)),
        ("ssim", "SSIM (↑ higher is better)", (0.0, 1.0)),
        ("psnr_db", "PSNR (dB, ↑ higher is better)", None),
    ]

    x = np.arange(len(resolutions))
    width = 0.78 / max(len(splits), 1)
    for col, (mkey, title, ylim) in enumerate(metrics):
        ax = axes[0, col]
        for s_idx, split in enumerate(splits):
            means = []
            sds = []
            for r in resolutions:
                st = by_res[r]["splits"].get(split, {}).get(mkey, {})
                means.append(st.get("mean") if st.get("mean") is not None else 0.0)
                sds.append(st.get("sample_sd") if st.get("sample_sd") is not None else 0.0)
            offset = (s_idx - (len(splits) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=sds,
                capsize=3,
                color=SPLIT_COLORS.get(split, "#64748b"),
                label=SPLIT_LABELS.get(split, split),
                alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r}×{r}" for r in resolutions])
        ax.set_title(title, fontsize=11, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        if mkey == "pcc":
            ax.axhline(0.0, color="#334155", linewidth=0.8, alpha=0.8)
        ax.grid(axis="y", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=8, loc="best")

    # Bottom row: validation loss convergence curves across seeds per resolution
    for col in range(3):
        ax = axes[1, col]
        if col >= len(resolutions):
            ax.axis("off")
            continue
        r = resolutions[col]
        seeds = by_res[r]["seeds"]
        histories = []
        for seed in seeds:
            hpath = runs_root / f"sz{r}_s{seed}" / "history.json"
            if hpath.is_file():
                hist = _read_json(hpath)
                histories.append(([row["epoch"] for row in hist], [row["val_loss"] for row in hist]))
        if not histories:
            ax.text(0.5, 0.5, "No history.json", ha="center", va="center")
            ax.axis("off")
            continue
        max_len = max(len(ys) for _, ys in histories)
        for xs, ys in histories:
            ax.plot(xs, ys, alpha=0.45, linewidth=1.2)
        grid = np.full((len(histories), max_len), np.nan)
        for i, (_, ys) in enumerate(histories):
            grid[i, : len(ys)] = ys
        with np.errstate(all="ignore"):
            mean_curve = np.nanmean(grid, axis=0)
        epochs = np.arange(1, max_len + 1)
        ax.plot(epochs, mean_curve, color="#0f172a", linewidth=2.2, label="Mean val loss")
        ax.set_title(f"{r}×{r} Validation Convergence (n={len(histories)} seeds)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Combined Loss (NPCC + 0.5 MSE)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Multi-Seed Resolution Matrix: Held-out ID vs. Out-of-Distribution Generalization",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def aggregate_matrix(
    output_dir: Path,
    specs: Sequence[Dict],
    seeds: Sequence[int],
    ood_suites: Sequence[str],
    metadata: Optional[Dict] = None,
) -> Dict:
    """Aggregate per-seed summaries into CSV, JSON, Markdown, and a plot."""
    runs_root = output_dir / "runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: List[Dict] = []
    by_resolution: Dict[str, Dict] = {}

    for spec in specs:
        size = int(spec["image_size"])
        key = str(size)
        split_buckets: Dict[str, Dict[str, List[Optional[float]]]] = {}
        best_vals: List[Optional[float]] = []
        epochs_done: List[Optional[float]] = []
        train_secs: List[Optional[float]] = []

        for seed in seeds:
            run_dir = runs_root / f"sz{size}_s{seed}"
            hist_path = run_dir / "history.json"
            best_val = None
            n_epochs = None
            if hist_path.is_file():
                hist = _read_json(hist_path)
                if hist:
                    best_val = min(h["val_loss"] for h in hist)
                    n_epochs = len(hist)
            best_vals.append(best_val)
            epochs_done.append(float(n_epochs) if n_epochs is not None else None)

            timing_path = run_dir / "timing.json"
            t_sec = None
            if timing_path.is_file():
                t_sec = _read_json(timing_path).get("train_seconds")
            train_secs.append(t_sec)

            targets = [("id_test", run_dir / "test" / "summary.json")]
            for suite_name in ood_suites:
                targets.append((suite_name, run_dir / "ood" / suite_name / "summary.json"))

            for split_name, summary_path in targets:
                if not summary_path.is_file():
                    continue
                data = _read_json(summary_path)
                bucket = split_buckets.setdefault(
                    split_name, {"pcc": [], "ssim": [], "psnr_db": [], "pairs": []}
                )
                pcc_mean = data["pcc"]["mean"]
                ssim_mean = data["ssim"]["mean"]
                psnr_mean = data["psnr_db"]["mean"]
                bucket["pcc"].append(pcc_mean)
                bucket["ssim"].append(ssim_mean)
                bucket["psnr_db"].append(psnr_mean)
                bucket["pairs"].append(data.get("pairs"))
                run_rows.append(
                    {
                        "image_size": size,
                        "seed": seed,
                        "split": split_name,
                        "pairs": data.get("pairs"),
                        "best_epoch": data.get("best_epoch"),
                        "epochs_completed": n_epochs,
                        "best_val_loss": best_val,
                        "train_seconds": t_sec,
                        "pcc": pcc_mean,
                        "ssim": ssim_mean,
                        "psnr_db": psnr_mean,
                    }
                )

        splits_summary = {}
        for split_name, bucket in split_buckets.items():
            splits_summary[split_name] = {
                "pairs_per_seed": bucket["pairs"][0] if bucket["pairs"] else None,
                "pcc": _stat_across_seeds(bucket["pcc"]),
                "ssim": _stat_across_seeds(bucket["ssim"]),
                "psnr_db": _stat_across_seeds(bucket["psnr_db"]),
            }

        by_resolution[key] = {
            "image_size": size,
            "config": spec,
            "seeds": list(seeds),
            "best_val_loss": _stat_across_seeds(best_vals),
            "epochs_completed": _stat_across_seeds(epochs_done),
            "train_seconds": _stat_across_seeds(train_secs),
            "splits": splits_summary,
        }

    summary = {
        "metadata": metadata or {},
        "by_resolution": by_resolution,
    }

    if run_rows:
        csv_path = output_dir / "matrix_runs.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(run_rows[0].keys()))
            writer.writeheader()
            writer.writerows(run_rows)

    (output_dir / "matrix_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    lines = [
        "| Resolution | Split | Seeds | Pairs/seed | PCC (mean ± SD) | SSIM (mean ± SD) | PSNR dB (mean ± SD) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rkey in sorted(by_resolution.keys(), key=lambda k: int(k)):
        entry = by_resolution[rkey]
        for split_name in ("id_test", "unseen_fonts", "natural_grayscale", "external_dir"):
            sp = entry["splits"].get(split_name)
            if not sp:
                continue
            lines.append(
                f"| {rkey}×{rkey} | {SPLIT_LABELS.get(split_name, split_name)} | "
                f"{sp['pcc']['n']} | {sp['pairs_per_seed']} | "
                f"{_fmt_pm(sp['pcc'], 4)} | {_fmt_pm(sp['ssim'], 4)} | {_fmt_pm(sp['psnr_db'], 2)} |"
            )
    (output_dir / "matrix_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _plot_matrix(summary, runs_root, output_dir / "matrix_comparison.png")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a multi-seed, multi-resolution experiment matrix with OOD evaluation."
    )
    parser.add_argument("--config", type=str, default=None, help="JSON preset config path")
    parser.add_argument("--sizes", type=int, nargs="+", default=None, help="Image sizes to run")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds per size")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--samples-per-image", type=int, default=None, help="Scattering conditions per image")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (0 disables)")
    parser.add_argument("--min-delta", type=float, default=None, help="Minimum val loss delta for patience")
    parser.add_argument("--image-dir", type=str, default=None, help="Optional custom training image directory")
    parser.add_argument("--dataset-mode", type=str, default=None, choices=["synthetic", "mixed"],
                        help="Dataset mode: synthetic or mixed (leak-free natural + procedural)")
    parser.add_argument("--ood-dir", type=str, default=None, help="Optional external OOD dir (e.g., MNIST PNGs)")
    parser.add_argument("--max-external-images", type=int, default=None, help="Cap images loaded from --ood-dir")
    parser.add_argument("--ood-samples-per-image", type=int, default=None, help="Scattering repeats per OOD image")
    parser.add_argument("--output", type=str, default=None, help="Matrix output directory")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse completed runs/OOD summaries")
    parser.add_argument("--aggregate-only", action="store_true", help="Only aggregate existing summaries")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    resolved = _resolve_specs(args)
    output_dir = Path(resolved[0]["output"])
    seeds = resolved[0]["seeds"]
    ood_samples = resolved[0]["ood_samples_per_image"]
    image_dir = resolved[0]["image_dir"]
    ood_dir = resolved[0]["ood_dir"]
    max_external = resolved[0]["max_external_images"]
    specs = [item["spec"] for item in resolved]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Experiment matrix device: {device} | torch={torch.__version__} | cpus={os.cpu_count()}")
    print(f"Output directory: {output_dir}")
    print(f"Resolutions: {[s['image_size'] for s in specs]} | Seeds: {seeds}")

    ood_suite_names = ["unseen_fonts", "natural_grayscale"]
    if ood_dir:
        ood_suite_names.append("external_dir")

    if not args.aggregate_only:
        for spec in specs:
            size = spec["image_size"]
            suites = build_default_ood_suites(
                image_size=size,
                external_dir=ood_dir,
                max_external_images=max_external,
            )
            for seed in seeds:
                run_dir = output_dir / "runs" / f"sz{size}_s{seed}"
                ckpt_dir = output_dir / "checkpoints" / f"sz{size}_s{seed}"
                _run_training(spec, seed, run_dir, ckpt_dir, image_dir, args.skip_existing)
                _run_ood(
                    spec,
                    seed,
                    run_dir,
                    ckpt_dir,
                    suites,
                    ood_samples_per_image=ood_samples,
                    device=device,
                    skip_existing=args.skip_existing,
                )

    metadata = {
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "seeds": seeds,
        "ood_suites": ood_suite_names,
        "ood_samples_per_image": ood_samples,
        "image_dir": image_dir,
        "ood_dir": ood_dir,
        "config": args.config,
    }
    aggregate_matrix(output_dir, specs, seeds, ood_suite_names, metadata=metadata)
    print("\n=== Matrix Summary ===")
    print((output_dir / "matrix_summary.md").read_text(encoding="utf-8"))
    print(f"Saved: {output_dir / 'matrix_summary.json'}")
    print(f"Saved: {output_dir / 'matrix_runs.csv'}")
    print(f"Saved: {output_dir / 'matrix_comparison.png'}")


if __name__ == "__main__":
    main()
