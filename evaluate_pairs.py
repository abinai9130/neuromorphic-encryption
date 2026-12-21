"""Score pre-aligned reference and reconstructed images with identical filenames."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from utils.evaluation import report, score


def load(path):
    with Image.open(path) as image:
        if image.mode != "L" or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path} must be a single 8-bit grayscale image")
        return np.array(image, dtype=np.float64) / 255


def evaluate(reference, reconstructed, output, origin):
    if reference.resolve() == reconstructed.resolve():
        raise ValueError("Use separate reference and reconstruction directories")

    def names(folder):
        return {p.name for p in folder.iterdir() if p.is_file()
                and p.suffix.lower() in {".png", ".tif", ".tiff", ".bmp"}}

    originals, predictions = names(reference), names(reconstructed)
    if originals != predictions:
        raise ValueError(f"Unmatched filenames: {sorted(originals ^ predictions)}")
    rows = []
    for name in sorted(originals):
        try:
            scores = score(load(reference / name), load(reconstructed / name))
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        rows.append(dict(filename=name, **scores))
    return report(rows, output, origin=origin, reference=str(reference),
                  reconstruction=str(reconstructed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reconstructed", type=Path)
    parser.add_argument("--origin", required=True, choices=["experiment", "simulation"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.reference, args.reconstructed, args.output, args.origin)
