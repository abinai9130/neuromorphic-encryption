"""Raster consistency check specific to the 15 supplied MATLAB graphics."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from audit_exports import read_blocks

# Axis maxima from labelled ticks and endpoints of the supplied TIFFs.
X_LIMIT = [1023, 600, 200, 800, 300, 480, 800, 1000, 1000, 1088, 433, 150, 300, 222, 100]
Y_LIMIT = [600, 300, 250, 300, 300, 320, 316, 313, 305, 300, 300, 311, 500, 600, 300]


def trace(rgb, top):
    # Lower right and upper right plots share the same dimensions.
    r, g, b = np.moveaxis(rgb[top:top+223, 499:792].astype(int), 2, 0)
    return (b - r > 50) & (b > g)


def render(values, xmax, ymax):
    canvas = Image.new("1", (293, 223))
    points = [(round(292*i/xmax), round(222*(1-v/ymax)))
              for i, v in enumerate(values, 1)]
    ImageDraw.Draw(canvas).line(points, fill=1)
    return np.asarray(canvas, dtype=bool)


def compare(observed, predicted):
    if not observed.any() or not predicted.any():
        raise ValueError("Empty trace")
    errors = np.concatenate([distance_transform_edt(~observed)[predicted],
                             distance_transform_edt(~predicted)[observed]])
    return round(100 * np.mean(errors <= 2), 3), round(float(errors.mean()), 4)


def inspect(root):
    for i, (xmax, ymax) in enumerate(zip(X_LIMIT, Y_LIMIT, strict=True), 1):
        txt, = root.rglob(f"output{i}.txt")
        tif, = root.rglob(f"output{i}Correlation Concurr_Corr.tif")
        a, b = read_blocks(txt)
        with Image.open(tif) as im:
            if im.size != (875, 656) or im.mode != "RGB":
                raise ValueError(tif.name)
            rgb = np.asarray(im)
        for name, values, top, ceiling in [("A", a, 361, 1), ("B", b, 50, ymax)]:
            observed = trace(rgb, top)
            pct, distance = compare(observed, render(values, xmax, ceiling))
            # Negative control keeps both endpoints and reverses interior order.
            control = values[:1] + values[-2:0:-1] + values[-1:]
            rev, rev_distance = compare(observed, render(control, xmax, ceiling))
            yield dict(output=i, block=name, x_max=xmax, y_max=ceiling,
                       within_2px_pct=pct, mean_error_px=distance,
                       reversed_within_2px_pct=rev, reversed_mean_error_px=rev_distance)


if __name__ == "__main__":
    rows = list(inspect(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
