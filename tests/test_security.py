import math
import unittest

import numpy as np
import torch

from utils.security import (
    adjacent_correlation,
    evaluate_ciphertext_metrics,
    evaluate_key_sensitivity,
    key_space_summary,
    npcr_uaci,
    shannon_entropy,
)


class SecurityMetricsTests(unittest.TestCase):
    def test_shannon_entropy_bounds(self):
        constant = np.full((16, 16), 0.5, dtype=np.float64)
        self.assertAlmostEqual(shannon_entropy(constant), 0.0, places=6)

        uniform = np.linspace(0.0, 1.0, 256, dtype=np.float64).reshape(16, 16)
        self.assertAlmostEqual(shannon_entropy(uniform), 8.0, places=4)

    def test_adjacent_correlation_patterns(self):
        constant = np.full((8, 8), 0.3, dtype=np.float64)
        c_const = adjacent_correlation(constant)
        self.assertTrue(all(math.isnan(v) for v in c_const.values()))

        ramp = np.tile(np.linspace(0.0, 1.0, 32), (32, 1))
        c_ramp = adjacent_correlation(ramp)
        self.assertGreater(c_ramp["horizontal"], 0.99)
        self.assertGreater(c_ramp["diagonal"], 0.99)

        noise = np.random.default_rng(123).random((64, 64))
        c_noise = adjacent_correlation(noise)
        self.assertTrue(all(abs(v) < 0.1 for v in c_noise.values()))

    def test_npcr_uaci_exact_cases(self):
        zeros = np.zeros((16, 16), dtype=np.float64)
        ones = np.ones((16, 16), dtype=np.float64)
        same = npcr_uaci(zeros, zeros)
        self.assertAlmostEqual(same["npcr_pct"], 0.0)
        self.assertAlmostEqual(same["uaci_pct"], 0.0)

        inv = npcr_uaci(zeros, ones)
        self.assertAlmostEqual(inv["npcr_pct"], 100.0)
        self.assertAlmostEqual(inv["uaci_pct"], 100.0)

    def test_key_space_summary(self):
        ks = key_space_summary(128, 128)
        self.assertEqual(ks["implementation_seed_bits"], 32)
        self.assertEqual(ks["implementation_key_count"], 2**32)
        self.assertTrue(ks["implementation_brute_forceable"])
        self.assertEqual(ks["theoretical_phase_mask_bits"], 128 * 128 * 8)

    def test_evaluate_ciphertext_and_key_sensitivity_smoke(self):
        rng = np.random.default_rng(0)
        images = [rng.random((16, 16)) for _ in range(2)]

        c_rows, c_summary = evaluate_ciphertext_metrics(images, key_seed=7)
        self.assertEqual(len(c_rows), 2)
        self.assertIn("autocorrelation_entropy", c_summary)
        self.assertIn("key_change_npcr_pct", c_summary)
        self.assertIn("plaintext_1px_npcr_pct", c_summary)

        model = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1), torch.nn.Sigmoid())
        untrained = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1), torch.nn.Sigmoid())
        k_rows, k_summary = evaluate_key_sensitivity(
            model=model,
            untrained_model=untrained,
            images=images,
            true_seed=7,
            alt_seeds=[101, 202],
            device=torch.device("cpu"),
        )
        # 2 images * (1 true + 1 raw + 1 untrained + 2 alt) = 10 rows
        self.assertEqual(len(k_rows), 10)
        self.assertEqual(k_summary["trained_alt_seeds"]["pcc"]["finite_count"], 4)
        self.assertEqual(k_summary["paired_delta_pcc_true_minus_alt"]["finite_count"], 2)


if __name__ == "__main__":
    unittest.main()
