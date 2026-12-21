import csv
from pathlib import Path
import unittest

import numpy as np

from check_export_plots import compare, render
from check_still_sources import standardize

DOCS = Path(__file__).resolve().parents[1] / "docs"


def read(name):
    with (DOCS / name).open() as f:
        return list(csv.DictReader(f))


class CrossChecks(unittest.TestCase):
    def test_plot_control(self):
        image = render([0, 1, .1, .5], 4, 1)
        self.assertEqual(compare(image, image), (100, 0))
        self.assertLess(compare(image, render([0, .1, 1, .5], 4, 1))[0], 50)
        with self.assertRaises(ValueError):
            compare(image, np.zeros_like(image))

    def test_still_comparison(self):
        a = np.array([[1, 4, 2], [2, 8, 4], [5, 2, 4]])
        x = standardize(a)
        np.testing.assert_allclose(x @ x.T, np.corrcoef(a))
        with self.assertRaises(ValueError):
            standardize(np.ones((2, 5)))

    def test_count_and_origin(self):
        records = read("recording-checks.csv")
        decoded = {x["file"]: int(x["decoded"]) for x in records}
        self.assertEqual(len(decoded), 10)
        self.assertEqual(sum(decoded.values()), 3693)
        self.assertEqual(sum(int(r["packets"]) for r in records), 3695)
        charts = read("still-sources.csv")
        for width in ("96", "144"):
            for entry in read("export-audit.csv"):
                if entry["count_check"] != "match":
                    continue
                candidates = [c for c in charts if c["chart"] == entry["output"]
                              and c["width"] == width]
                self.assertEqual({c["video"]: int(c["frames"]) for c in candidates}, decoded)
                best = max(candidates, key=lambda c: float(c["max_still_correlation"]))
                self.assertEqual((best["video"], best["best_index_zero_based"]),
                                 (entry["video"], "0"))

    def test_plots_and_subsets(self):
        plots = read("plot-checks.csv")
        self.assertEqual(len(plots), 30)
        for p in plots:
            self.assertLess(float(p["mean_error_px"]), float(p["reversed_mean_error_px"]))
        sensitivities = read("sensitivity.csv")
        for row in sensitivities:
            if row["group"] == "strict_video_available" and row["endpoints"] == "included":
                self.assertEqual(int(row["entries_per_block"]), 2429)
                self.assertEqual(int(row["files"]), 7)
                return
        self.fail("Missing strict subset")
