"""Compare published acquisition panels A and B to the uploaded videos."""
import csv
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from check_still_sources import standardize


def extract(pdf, page, shape):
    with TemporaryDirectory() as directory:
        subprocess.run(["pdfimages", "-f", str(page), "-l", str(page), "-png",
                        pdf, Path(directory) / "img"], check=True)
        images = []
        for path in Path(directory).glob("*.png"):
            with Image.open(path) as im:
                if im.size == shape and im.mode == "RGB":
                    images.append(im.convert("L"))
        image, = images
        return image


def compare(root, pdf, extra=None):
    figure = extract(pdf, 10, (361, 211))
    control = extract(pdf, 34, (640, 480))
    panels = {"6A": figure.crop((12, 10, 201, 107)),
              "6B": figure.crop((12, 114, 201, 202)), "page34": control}
    with Path("docs/recording-checks.csv").open() as source:
        recordings = [(root, r) for r in csv.DictReader(source)]
    if extra:
        with Path("docs/recovered-recordings.csv").open() as source:
            recordings.extend((extra, r) for r in csv.DictReader(source))
    for folder, row in recordings:
        path, = folder.rglob(row["file"])
        run = subprocess.run(["ffmpeg", "-nostdin", "-threads", "1", "-err_detect",
                              "explode", "-i", str(path), "-an", "-vsync", "0",
                              "-vf", "showinfo", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                             capture_output=True)
        frames = np.frombuffer(run.stdout, np.uint8).reshape(-1, 480, 640)
        ids = [round(float(t)*int(row["fps"])) for t in re.findall(rb"pts_time:([\d.]+)", run.stderr)]
        if len(frames) != len(ids) or len(ids) != int(row["decoded"]):
            raise ValueError(path.name)
        for width in (96, 144):
            size = (width, width*3//4)
            def thumbnail(im):
                return np.asarray(im.resize(size, Image.Resampling.BOX)).flatten()
            refs = standardize(np.stack([thumbnail(p) for p in panels.values()]))
            candidates = standardize(np.stack([thumbnail(Image.fromarray(f)) for f in frames]))
            for key, scores in zip(panels, refs @ candidates.T, strict=True):
                first, second = np.argsort(scores)[-2:][::-1]
                yield dict(panel=key, width=width, video=path.name, readable=len(ids),
                           best_frame_zero_based=ids[first], best_r=round(scores[first], 6),
                           runner_up_frame=ids[second], runner_up_r=round(scores[second], 6))


if __name__ == "__main__":
    rows = list(compare(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None))
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
