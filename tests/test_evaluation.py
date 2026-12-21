import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from evaluate_pairs import evaluate
from utils.evaluation import score


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(256).reshape(16, 16) / 255

    def test_identity_and_inversion(self):
        exact = score(self.x, self.x)
        self.assertAlmostEqual(exact["pcc"], 1)
        self.assertEqual(exact["ssim"], 1)
        self.assertEqual(exact["psnr_db"], math.inf)
        self.assertAlmostEqual(score(self.x, 1 - self.x)["pcc"], -1)

    def test_local_ssim_and_fixed_range(self):
        a = np.zeros((7, 14))
        b = a.copy()
        b[:, 7:] = 1
        # Average the eight windows with 0 through 7 bright columns.
        mu = np.arange(8) / 7
        variance = mu * (1 - mu) * 49 / 48
        expected = (0.0001 / (mu**2 + 0.0001) * 0.0009 / (variance + 0.0009))
        metrics = score(a, b)
        self.assertAlmostEqual(metrics["ssim"], expected.mean())
        self.assertAlmostEqual(metrics["psnr_db"], 10 * math.log10(2))
        self.assertTrue(math.isnan(metrics["pcc"]))

    def test_reject_invalid_images(self):
        for bad in (self.x.T[:8], self.x + 1, self.x * np.nan, self.x[:, :, None]):
            with self.assertRaises(ValueError):
                score(self.x, bad)

    def test_pair_report_and_missing_file(self):
        with TemporaryDirectory() as tmp:
            ref, pred, out = (Path(tmp) / n for n in ("ref", "pred", "out"))
            ref.mkdir()
            pred.mkdir()
            image = Image.fromarray((255 * self.x).astype("uint8"))
            image.save(ref / "a.png")
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                evaluate(ref, pred, out, "simulation")
            image.save(pred / "a.png")
            image.save(ref / "b.png")
            Image.new("L", image.size).save(pred / "b.png")
            evaluate(ref, pred, out, "simulation")
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["origin"], "simulation")
            self.assertEqual(summary["pairs"], 2)
            self.assertEqual(summary["psnr_db"]["finite_count"], 1)
            self.assertIsNone(summary["pcc"]["sample_sd"])
            with (out / "scores.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["filename"] for r in rows], ["a.png", "b.png"])
