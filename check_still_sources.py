"""Identify possible sources of embedded chart stills among individually readable frames."""
import csv
import re
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image


def standardize(matrix):
    matrix = matrix.astype(float)
    matrix -= matrix.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Constant image")
    return matrix / norms


def matches(root, manifest, width=144):
    height = width * 3 // 4
    stills = []
    for i in range(1, 16):
        path, = root.rglob(f"output{i}Correlation Concurr_Corr.tif")
        with Image.open(path) as im:
            panel = im.crop((115, 362, 406, 583)).convert("L")
            stills.append(np.asarray(panel.resize((width, height), Image.Resampling.BOX)).ravel())
    refs = standardize(np.stack(stills))
    results = []
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if not row["check"].startswith("strict_decode_"):
                continue
            path, = root.rglob(row["file"])
            run = subprocess.run([
                "ffmpeg", "-v", "info", "-threads", "1", "-err_detect", "explode",
                "-i", str(path), "-map", "0:v:0", "-vsync", "0",
                "-vf", f"scale={width}:{height}:flags=area,showinfo", "-pix_fmt", "gray",
                "-f", "rawvideo", "-"
            ], capture_output=True)
            timestamps = re.findall(rb"pts_time:([-0-9.]+)", run.stderr)
            positions = [round(float(t)*30) for t in timestamps]
            frames = np.frombuffer(run.stdout, np.uint8).reshape(-1, width*height)
            if len(frames) != len(positions) or not len(frames):
                raise ValueError(path.name)
            scores = refs @ standardize(frames).T
            for i, series in enumerate(scores, 1):
                results.append(dict(chart=i, video=path.name, width=width,
                                    frames=len(series), best_index_zero_based=positions[series.argmax()],
                                    first_frame_correlation=round(float(series[0]), 6),
                                    max_still_correlation=round(float(series.max()), 6)))
    return results


if __name__ == "__main__":
    rows = matches(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
