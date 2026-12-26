"""Unit tests for OOD benchmark suites and multi-seed experiment aggregation."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from models.unet import UNet
from run_experiments import aggregate_matrix
from utils.ood import (
    build_natural_grayscale_suite,
    build_unseen_fonts_suite,
    evaluate_ood_suite,
    load_external_image_suite,
)


class OodAndMatrixTests(unittest.TestCase):
    def test_unseen_fonts_and_natural_suites(self):
        font_imgs, font_names = build_unseen_fonts_suite(32)
        self.assertGreater(len(font_imgs), 10)
        self.assertEqual(len(font_imgs), len(font_names))
        for arr in font_imgs:
            self.assertEqual(arr.shape, (32, 32))
            self.assertEqual(arr.dtype, np.float32)
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 1.0)

        nat_imgs, nat_names = build_natural_grayscale_suite(32, image_names=("camera", "coins", "horse"))
        self.assertEqual(nat_names, ["camera", "coins", "horse"])
        for arr in nat_imgs:
            self.assertEqual(arr.shape, (32, 32))
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 1.0)

    def test_external_image_dir_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "digit_0"
            sub.mkdir()
            Image.fromarray(np.zeros((28, 28), dtype=np.uint8)).save(sub / "a.png")
            Image.fromarray(np.full((28, 28), 255, dtype=np.uint8)).save(root / "b.jpg")
            (root / "ignore.txt").write_text("not an image", encoding="utf-8")

            imgs, names = load_external_image_suite(str(root), image_size=32)
            self.assertEqual(len(imgs), 2)
            self.assertEqual(len(names), 2)
            self.assertEqual(imgs[0].shape, (32, 32))

            capped_imgs, _ = load_external_image_suite(str(root), image_size=32, max_images=1)
            self.assertEqual(len(capped_imgs), 1)

    def test_evaluate_ood_suite_deterministic(self):
        torch.manual_seed(0)
        model = UNet(in_channels=1, out_channels=1, features=[8, 16])
        imgs, names = build_natural_grayscale_suite(32, image_names=("camera", "coins"))
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1"
            out2 = Path(tmp) / "run2"
            s1 = evaluate_ood_suite(
                model, imgs, names, 32, str(out1), suite_name="nat", seed=7, samples_per_image=1
            )
            s2 = evaluate_ood_suite(
                model, imgs, names, 32, str(out2), suite_name="nat", seed=7, samples_per_image=1
            )
            self.assertEqual(s1["pairs"], 2)
            self.assertAlmostEqual(s1["pcc"]["mean"], s2["pcc"]["mean"], places=6)
            self.assertTrue((out1 / "scores.csv").is_file())
            self.assertTrue((out1 / "summary.json").is_file())

    def test_aggregate_matrix_mean_sd_and_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = [1, 2, 3]
            specs = [{"image_size": 32, "epochs": 2, "batch_size": 2, "lr": 1e-3, "samples_per_image": 1}]
            pcc_vals = {1: 0.6, 2: 0.7, 3: 0.8}
            for seed in seeds:
                run_dir = root / "runs" / f"sz32_s{seed}"
                (run_dir / "test").mkdir(parents=True)
                (run_dir / "ood" / "unseen_fonts").mkdir(parents=True)
                (run_dir / "history.json").write_text(
                    json.dumps([{"epoch": 1, "train_loss": 0.1, "val_loss": -0.2}]),
                    encoding="utf-8",
                )
                payload = {
                    "pairs": 5,
                    "best_epoch": 1,
                    "pcc": {"finite_count": 5, "mean": pcc_vals[seed], "sample_sd": 0.05},
                    "ssim": {"finite_count": 5, "mean": 0.2, "sample_sd": 0.02},
                    "psnr_db": {"finite_count": 5, "mean": 9.0, "sample_sd": 0.5},
                }
                (run_dir / "test" / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
                ood_payload = dict(payload, pcc={"finite_count": 24, "mean": pcc_vals[seed] - 0.1, "sample_sd": 0.05})
                (run_dir / "ood" / "unseen_fonts" / "summary.json").write_text(
                    json.dumps(ood_payload), encoding="utf-8"
                )

            summary = aggregate_matrix(root, specs, seeds, ["unseen_fonts"], metadata={"device": "cpu"})
            id_pcc = summary["by_resolution"]["32"]["splits"]["id_test"]["pcc"]
            self.assertEqual(id_pcc["n"], 3)
            self.assertAlmostEqual(id_pcc["mean"], 0.7, places=6)
            self.assertAlmostEqual(id_pcc["sample_sd"], 0.1, places=6)
            self.assertTrue((root / "matrix_runs.csv").is_file())
            self.assertTrue((root / "matrix_summary.md").is_file())
            self.assertTrue((root / "matrix_comparison.png").is_file())

    def test_mixed_dataset_is_leak_free_and_diverse(self):
        from utils.dataset import DISJOINT_NATURAL_TRAIN_SOURCES, NeuromorphicEncryptionDataset
        from utils.ood import NATURAL_IMAGE_NAMES

        # Enforce strict train/OOD disjointness (zero leakage)
        overlap = set(DISJOINT_NATURAL_TRAIN_SOURCES) & set(NATURAL_IMAGE_NAMES)
        self.assertEqual(overlap, set(), f"Leakage between train and OOD images: {overlap}")

        ds_a = NeuromorphicEncryptionDataset(image_size=32, samples_per_image=1, seed=42, dataset_mode="mixed")
        ds_b = NeuromorphicEncryptionDataset(image_size=32, samples_per_image=1, seed=42, dataset_mode="mixed")
        self.assertEqual(len(ds_a.images), len(ds_b.images))
        self.assertGreater(len(ds_a.images), 100)
        np.testing.assert_allclose(ds_a.images[-1], ds_b.images[-1])

        # Verify continuous-tone non-binary diversity exists
        non_binary = sum(len(np.unique(img)) > 16 for img in ds_a.images)
        self.assertGreaterEqual(non_binary, 50)
        for img in ds_a.images:
            self.assertEqual(img.shape, (32, 32))
            self.assertGreaterEqual(float(img.min()), 0.0)
            self.assertLessEqual(float(img.max()), 1.0)

        train_ds, val_ds, test_ds = ds_a.split()
        self.assertGreater(len(train_ds), len(val_ds))
        self.assertGreater(len(test_ds), 5)

    def test_preset_configs_are_valid_json(self):
        for rel in (
            "examples/experiments/cpu_matrix.json",
            "examples/experiments/cpu_256_convergence.json",
            "examples/experiments/cpu_mixed_ood.json",
            "examples/experiments/gpu_paper_scale.json",
        ):
            data = json.loads(Path(rel).read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(data["seeds"]), 3)
            self.assertGreaterEqual(len(data["specs"]), 1)
            for spec in data["specs"]:
                self.assertIn("image_size", spec)
                self.assertIn("epochs", spec)

        nb = json.loads(Path("notebooks/gpu_paper_scale.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        self.assertTrue(Path("requirements-gpu.txt").is_file())


if __name__ == "__main__":
    unittest.main()
