"""Full-reference metrics on aligned grayscale images in [0, 1]."""
import csv
import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity


def pcc(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def score(reference, reconstruction):
    a, b = (np.asarray(x, dtype=np.float64) for x in (reference, reconstruction))
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 7:
        raise ValueError("Expected equal grayscale dimensions of at least 7x7")
    for x in (a, b):
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Expected finite intensities in [0, 1]")
    mse = np.mean((a - b) ** 2)
    return {
        "pcc": pcc(a, b),
        "ssim": float(structural_similarity(a, b, data_range=1, win_size=7)),
        "psnr_db": float(-10 * np.log10(mse)) if mse else float("inf"),
    }


def report(rows, directory, **metadata):
    if not rows:
        raise ValueError("No image pairs to evaluate")
    summary = dict(metadata, pairs=len(rows))
    for name in ("pcc", "ssim", "psnr_db"):
        values = np.array([row[name] for row in rows])
        valid = values[np.isfinite(values)]
        summary[name] = {
            "finite_count": len(valid),
            "mean": float(valid.mean()) if valid.size else None,
            "sample_sd": float(valid.std(ddof=1)) if valid.size > 1 else None,
        }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (directory / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return summary
