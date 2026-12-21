"""Cross-check a frozen export summary using decimal arithmetic and strict decoding."""
import argparse
import csv
from decimal import Decimal
import hashlib
from pathlib import Path
import subprocess
import sys

from PIL import Image


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_text(path, row):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    count, flag = map(Decimal, lines.pop().split())
    n = int(row["rows_per_block"])
    check(count == n - 1 and flag == 1 and len(lines) == 2*n, path.name)
    for prefix, part in (("a", lines[:n]), ("b", lines[n:])):
        values = [Decimal(x) for x in part]
        check(all(x.is_finite() for x in values), path.name)
        ordered = sorted(values)
        median = (ordered[(n-1)//2] + ordered[n//2]) / 2
        stats = dict(first=values[0], last=values[-1], zeros=values.count(0),
                     min=ordered[0], max=ordered[-1], median=median)
        for field, value in stats.items():
            key = f"{prefix}_{field}"
            check(abs(value - Decimal(row[key])) <= Decimal("1e-12"), f"{path.name} {key}")


def verify_video(path, row):
    run = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
        "-i", str(path), "-map", "0:v:0", "-vsync", "0", "-progress", "pipe:1",
        "-f", "null", "-"
    ], text=True, capture_output=True)
    if run.returncode or run.stderr:
        print(path.name, run.stderr[:300], file=sys.stderr)
        return "strict_decode_failed"
    frames = [int(line[6:]) for line in run.stdout.splitlines() if line.startswith("frame=")]
    check(frames and frames[-1] == int(row["frames"]), path.name)
    return "strict_decode_passed"


def verify(root, summary):
    inputs = {}
    for p in root.rglob("output*"):
        if p.is_file() and p.suffix in {".avi", ".mp4", ".txt", ".tif"}:
            check(p.name not in inputs, f"Duplicate filename {p.name}")
            inputs[p.name] = p
    seen = set()
    with summary.open() as source:
        for row in csv.DictReader(source):
            stem = "output" + row["output"]
            check(row["target"] == "unknown", stem)
            files = []
            if row["rows_per_block"]:
                files.append(stem + ".txt")
            if row["tiff"]:
                files.append(stem + "Correlation Concurr_Corr.tif")
            if row["video"]:
                files.append(row["video"])
            for name in files:
                if name in seen:
                    continue
                seen.add(name)
                path = inputs[name]
                if path.suffix == ".txt":
                    verify_text(path, row)
                    result = "statistics_passed"
                elif path.suffix == ".tif":
                    with Image.open(path) as image:
                        image.load()
                        check(image.n_frames == 1 and image.format == "TIFF", name)
                        check(f"{image.width}x{image.height} {image.mode}" == row["tiff"], name)
                        check("MATLAB" in str(image.tag_v2.get(270)), name)
                    result = "chart_metadata_passed"
                else:
                    result = verify_video(path, row)
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                yield name, path.stat().st_size, digest, result
    check(seen and seen == inputs.keys(), f"Unexpected files {inputs.keys() - seen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    rows = list(verify(args.root, args.summary))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["file", "bytes", "sha256", "check"])
    writer.writerows(rows)
    if any(row[-1].endswith("_failed") for row in rows):
        sys.exit(1)
