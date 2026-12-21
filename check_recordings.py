"""Check presentation timestamps, packet identity and strict frame decoding."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from fractions import Fraction


def inspect(path, seen):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,time_base,avg_frame_rate:packet=pts,pos,size",
        "-of", "json", str(path)]))
    stream = info["streams"][0]
    packets = sorted(info["packets"], key=lambda p: p["pts"])
    rate = Fraction(stream["avg_frame_rate"])
    stamps = [p["pts"] * Fraction(stream["time_base"]) for p in packets]
    irregular = sum(t != stamps[0] + i / rate for i, t in enumerate(stamps))
    local = set()
    with path.open("rb") as f:
        for p in packets:
            f.seek(int(p["pos"]))
            data = f.read(int(p["size"]))
            if len(data) != int(p["size"]):
                raise ValueError(path.name)
            local.add(hashlib.sha256(data).digest())
    shared = len(local & seen)
    seen.update(local)
    run = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "info", "-threads", "1", "-err_detect",
        "explode", "-i", str(path), "-vf", "showinfo", "-an", "-f", "null", "-"
    ], capture_output=True, text=True)
    decoded = [Fraction(int(s)) * Fraction(stream["time_base"]) for s in
               re.findall(r"\bn:\s*\d+\s+pts:\s*(-?\d+)", run.stderr)]
    if not decoded or not set(decoded).issubset(stamps):
        raise ValueError(f"Check time base for {path.name}")
    set_decoded = set(decoded)
    missing = [i for i, t in enumerate(stamps) if t not in set_decoded]
    if stream["codec_name"] == "mjpeg":
        # Independently test each suspect packet as a stand-alone JPEG.
        with path.open("rb") as f:
            for i in missing:
                p = packets[i]
                f.seek(int(p["pos"]))
                test = subprocess.run([
                    "ffmpeg", "-v", "error", "-xerror", "-err_detect", "explode",
                    "-f", "mjpeg", "-i", "-", "-f", "null", "-"
                ], input=f.read(int(p["size"])), capture_output=True)
                if test.returncode == 0:
                    raise ValueError(f"Could not confirm error at {i}")
    return dict(file=path.name, packets=len(packets), fps=str(rate),
                off_grid=irregular, duplicate_packets=len(packets)-len(local),
                shared_with_earlier_files=shared, decoded=len(decoded),
                failed_index_zero_based=" ".join(map(str, missing)),
                failed_time_s=" ".join(f"{float(stamps[i]):.6f}" for i in missing))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    paths = sorted((p for p in root.rglob("output*") if p.suffix in (".avi", ".mp4")),
                   key=lambda p: int(re.search(r"\d+", p.name)[0]))
    seen = set()
    rows = [inspect(p, seen) for p in paths]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
