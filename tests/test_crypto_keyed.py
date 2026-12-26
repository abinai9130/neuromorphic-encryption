"""Unit tests for 256-bit crypto primitives, AEAD wrapper, and FiLM KeyedUNet."""

import unittest

import numpy as np
import torch

from models.unet import KeyedUNet
from utils.crypto import (
    decrypt_autocorrelation,
    derive_key_bytes,
    derive_key_vector,
    encrypt_autocorrelation,
    flip_key_bit,
    generate_key,
    phase_rng_from_key,
)
from utils.security import evaluate_aead_metrics, evaluate_keyed_sensitivity
from utils.speckle_physics import encrypt_image


class CryptoAndKeyedTests(unittest.TestCase):
    def test_key_derivation_and_single_bit_flip(self):
        k_rand = generate_key()
        self.assertEqual(len(k_rand), 32)
        k1 = derive_key_bytes("passphrase-a")
        k2 = derive_key_bytes("passphrase-a")
        k3 = derive_key_bytes("passphrase-b")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertEqual(len(derive_key_bytes(123456789012345678901234567890)), 32)

        k_flip = flip_key_bit(k1, 0)
        self.assertNotEqual(k1, k_flip)
        self.assertEqual(sum(bin(a ^ b).count("1") for a, b in zip(k1, k_flip)), 1)

        v1 = derive_key_vector(k1, dim=64)
        v2 = derive_key_vector(k_flip, dim=64)
        self.assertEqual(v1.shape, (64,))
        self.assertLess(abs(float(np.corrcoef(v1, v2)[0, 1])), 0.5)

    def test_256bit_phase_rng_in_speckle_physics(self):
        img = np.zeros((32, 32), dtype=np.float32)
        img[8:24, 8:24] = 1.0
        k = derive_key_bytes("test-key")
        k_flip = flip_key_bit(k, 7)

        ac1, meta1 = encrypt_image(img, key_bytes=k)
        ac2, _ = encrypt_image(img, key_bytes=k)
        ac3, _ = encrypt_image(img, key_bytes=k_flip)

        self.assertEqual(meta1["key_mode"], "256bit-hmac-pcg64")
        np.testing.assert_allclose(ac1, ac2)
        self.assertFalse(np.allclose(ac1, ac3))

    def test_aead_roundtrip_and_tamper_rejection(self):
        rng = np.random.default_rng(0)
        arr = rng.random((32, 32), dtype=np.float32)
        key = derive_key_bytes("aead-secret")

        pkg = encrypt_autocorrelation(arr, key)
        dec = decrypt_autocorrelation(pkg, key)
        # 8-bit quantization round-trip error <= 0.5 / 255
        self.assertLessEqual(float(np.max(np.abs(arr - dec))), 1.0 / 255.0 + 1e-6)

        with self.assertRaises(ValueError):
            decrypt_autocorrelation(pkg, flip_key_bit(key, 12))

        tampered = dict(pkg)
        ct = bytearray(pkg["ciphertext"])
        ct[0] ^= 1
        tampered["ciphertext"] = bytes(ct)
        with self.assertRaises(ValueError):
            decrypt_autocorrelation(tampered, key)

        bad_nonce = dict(pkg, nonce=bytes([pkg["nonce"][0] ^ 1]) + pkg["nonce"][1:])
        with self.assertRaises(ValueError):
            decrypt_autocorrelation(bad_nonce, key)

    def test_keyed_unet_forward_and_shape_validation(self):
        model = KeyedUNet(in_channels=1, out_channels=1, features=[8, 16], key_dim=32, key_embed_dim=32)
        x = torch.rand(2, 1, 32, 32)
        kv = torch.randn(2, 32)
        out = model(x, kv)
        self.assertEqual(out.shape, (2, 1, 32, 32))
        self.assertGreaterEqual(float(out.detach().min()), 0.0)
        self.assertLessEqual(float(out.detach().max()), 1.0)
        with self.assertRaises(ValueError):
            model(x, torch.randn(2, 16))

    def test_keyed_security_and_aead_evaluators_smoke(self):
        torch.manual_seed(0)
        model = KeyedUNet(in_channels=1, out_channels=1, features=[8, 16], key_dim=32, key_embed_dim=32)
        untrained = KeyedUNet(in_channels=1, out_channels=1, features=[8, 16], key_dim=32, key_embed_dim=32)
        key = derive_key_bytes("eval-smoke-key")
        imgs = [np.pad(np.ones((16, 16), dtype=np.float32), 8)]

        rows, summary = evaluate_keyed_sensitivity(model, untrained, imgs, key, num_wrong_keys=3)
        self.assertGreater(len(rows), 5)
        self.assertIn("paired_delta_pcc_true_minus_1bit_flip", summary)
        self.assertIn("paired_delta_pcc_true_minus_random_wrong", summary)

        aead = evaluate_aead_metrics(imgs, key, num_auth_trials=5)
        self.assertEqual(aead["auth_checks"]["wrong_key_rejection_rate"], 1.0)
        self.assertEqual(aead["auth_checks"]["tamper_rejection_rate"], 1.0)
        self.assertGreater(aead["metrics"]["aead_entropy"]["mean"], 7.5)

    def test_keyed_matrix_aggregation_and_plot(self):
        import json
        from pathlib import Path
        import tempfile
        from run_keyed_matrix import aggregate_keyed_matrix

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = [1, 2, 3]
            for s, tp in ((1, 0.7), (2, 0.75), (3, 0.8)):
                rdir = root / "runs" / f"sz32_s{s}"
                (rdir / "ood" / "unseen_fonts_true_key").mkdir(parents=True)
                (rdir / "ood" / "unseen_fonts_1bit_wrong").mkdir(parents=True)
                (rdir / "history.json").write_text(json.dumps([{"epoch": 1, "val_loss": -0.3}]), encoding="utf-8")
                (rdir / "timing.json").write_text(json.dumps({"train_seconds": 10.0}), encoding="utf-8")
                sec = {
                    "trained_true_key": {"pcc": {"mean": tp}, "ssim": {"mean": 0.2}, "psnr_db": {"mean": 11.0}},
                    "trained_1bit_flipped_keys": {"pcc": {"mean": 0.1}, "ssim": {"mean": 0.03}, "psnr_db": {"mean": 6.5}},
                    "trained_random_wrong_keys": {"pcc": {"mean": 0.08}, "ssim": {"mean": 0.03}, "psnr_db": {"mean": 6.3}},
                    "untrained_baseline": {"pcc": {"mean": -0.02}, "ssim": {"mean": 0.04}, "psnr_db": {"mean": 6.6}},
                    "raw_autocorr_baseline": {"pcc": {"mean": 0.14}, "ssim": {"mean": 0.02}, "psnr_db": {"mean": 8.7}},
                    "paired_delta_pcc_true_minus_1bit_flip": {"mean": tp - 0.1},
                    "paired_delta_pcc_true_minus_random_wrong": {"mean": tp - 0.08},
                }
                (rdir / "security_summary.json").write_text(json.dumps(sec), encoding="utf-8")
                for sub, pval in (("unseen_fonts_true_key", tp - 0.1), ("unseen_fonts_1bit_wrong", 0.05)):
                    (rdir / "ood" / sub / "summary.json").write_text(
                        json.dumps({"pcc": {"mean": pval}, "ssim": {"mean": 0.05}, "psnr_db": {"mean": 9.0}}),
                        encoding="utf-8",
                    )

            summary = aggregate_keyed_matrix(root, [32], seeds, metadata={"device": "cpu"})
            st = summary["by_resolution"]["32"]["id_security"]["trained_true_key"]["pcc"]
            self.assertEqual(st["n"], 3)
            self.assertAlmostEqual(st["mean"], 0.75, places=6)
            self.assertAlmostEqual(st["sample_sd"], 0.05, places=6)
            self.assertTrue((root / "matrix_keyed_summary.md").is_file())
            self.assertTrue((root / "matrix_keyed_runs.csv").is_file())
            self.assertTrue((root / "matrix_keyed_comparison.png").is_file())


if __name__ == "__main__":
    unittest.main()
