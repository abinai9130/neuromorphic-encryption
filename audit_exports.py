"""Inventory MATLAB export structure and independently count decoded video frames."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from PIL import Image


def read_blocks(path):
    lines = path.read_text(encoding="utf-8-sig").strip().splitlines()
    n = len(lines) // 2
    if not n or len(lines) != 2*n + 1:
        raise ValueError(f"{path.name} needs two blocks and a footer")
    if [float(x) for x in lines[-1].split()] != [n-1, 1]:
        raise ValueError(f"{path.name} has an unexpected footer")
    values = list(map(float, lines[:-1]))
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path.name} contains nonfinite data")
    return values[:n], values[n:]


def block_length(path):
    return len(read_blocks(path)[0])


def describe(blocks):
    """Keep endpoints visible and include all rows in the summaries."""
    fields = {}
    for name, values in zip(("a", "b"), blocks, strict=True):
        for label, value in (("first", values[0]), ("last", values[-1]),
                             ("min", min(values)), ("median", median(values)),
                             ("max", max(values)), ("zeros", values.count(0))):
            fields[f"{name}_{label}"] = value
    return fields


def probe(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,codec_name,avg_frame_rate,nb_read_frames",
        "-of", "json", str(path)
    ], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    return dict(video=path.name, decoder_messages=bool(result.stderr), codec=stream["codec_name"],
                dimensions=f"{stream['width']}x{stream['height']}",
                playback_fps=stream["avg_frame_rate"], frames=int(stream["nb_read_frames"]))


def inventory(root, summarize=False):
    groups = {}
    for path in sorted(root.rglob("output*")):
        match = re.fullmatch(r"output(\d+)(\.txt|Correlation Concurr_Corr\.tif|(?: \(\d+\))?\.avi|_h264\.mp4)", path.name)
        if not match or not path.is_file():
            continue
        files = groups.setdefault(int(match[1]), {})
        if path.suffix in files:
            raise ValueError(f"Ambiguous files for {path.name}")
        files[path.suffix] = path
    if not groups:
        raise ValueError("No numbered exports found")
    for index, files in sorted(groups.items()):
        blocks = read_blocks(files[".txt"]) if ".txt" in files else None
        n = len(blocks[0]) if blocks else None
        extra = {"target": "unknown"} if summarize else {}
        if summarize and blocks:
            extra.update(describe(blocks))
        chart = ""
        if ".tif" in files:
            with Image.open(files[".tif"]) as im:
                im.load()
                chart = f"{im.width}x{im.height} {im.mode}"
        videos = [probe(files[ext]) for ext in (".avi", ".mp4") if ext in files]
        for video in videos or [{}]:
            status = "unverified"
            if n and video:
                status = "match" if n == video["frames"] else "mismatch"
            yield dict(output=index, rows_per_block=n, tiff=chart, **video, count_check=status, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--summarize", action="store_true",
                        help="Include descriptive statistics for both unlabeled series")
    args = parser.parse_args()
    rows = list(inventory(args.directory, args.summarize))
    fields = [
        "output", "rows_per_block", "tiff", "video", "codec", "dimensions",
        "playback_fps", "frames", "decoder_messages", "count_check"]
    if args.summarize:
        fields.append("target")
        fields.extend(dict.fromkeys(k for row in rows for k in row if k.startswith(("a_", "b_"))))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
