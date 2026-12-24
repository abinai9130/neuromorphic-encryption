import random
import unittest

import numpy as np
import torch

from models.unet import NPCCLoss
from utils.speckle_physics import generate_training_pair, simulate_events
from utils.training import restore_rng, rng_state


class PhysicsAndLossGuardTests(unittest.TestCase):
    def test_simulate_events_validates_frames_and_threshold(self):
        frame = np.ones((8, 8), dtype=np.float64)
        with self.assertRaises(ValueError):
            simulate_events([])
        with self.assertRaises(ValueError):
            simulate_events([frame])
        with self.assertRaises(ValueError):
            simulate_events([frame, frame], threshold=0.0)
        with self.assertRaises(ValueError):
            simulate_events([frame, frame], threshold=-0.1)

    def test_simulate_events_polarity_matches_contrast_change(self):
        prev = np.full((4, 4), 1.0, dtype=np.float64)
        curr = np.full((4, 4), 1.0, dtype=np.float64)
        curr[0, 0] = 2.0   # positive log change > 0.2
        curr[1, 1] = 0.5   # negative log change < -0.2
        events = simulate_events([prev, curr], threshold=0.2)
        self.assertAlmostEqual(events[0, 0], 0.2)
        self.assertAlmostEqual(events[1, 1], -0.2)
        self.assertAlmostEqual(events[2, 2], 0.0)

    def test_generate_training_pair_clips_out_of_range_and_forwards_threshold(self):
        image = np.full((16, 16), 1.5, dtype=np.float64)
        image[:8, :] = -0.5
        autocorr, ground_truth = generate_training_pair(
            image, key_seed=123, num_shifts=2, shift_pixels=1,
            event_threshold=0.2, target_size=32,
        )
        self.assertEqual(autocorr.shape, (32, 32))
        self.assertEqual(ground_truth.shape, (32, 32))
        self.assertAlmostEqual(float(ground_truth[0, 0]), 0.0)
        self.assertAlmostEqual(float(ground_truth[-1, -1]), 1.0)

        # Very high event threshold should suppress all events -> zero autocorrelation
        quiet_corr, _ = generate_training_pair(
            image, key_seed=123, num_shifts=2, shift_pixels=1,
            event_threshold=1e6, target_size=32,
        )
        self.assertTrue(np.all(quiet_corr == 0.0))

    def test_generate_training_pair_without_seed_preserves_global_numpy_rng(self):
        image = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float64).reshape(16, 16)
        np.random.seed(99)
        before = np.random.get_state()[1].copy()
        generate_training_pair(image, key_seed=None, target_size=16)
        after = np.random.get_state()[1]
        np.testing.assert_array_equal(before, after)

    def test_npcc_loss_handles_non_contiguous_tensors(self):
        loss_fn = NPCCLoss()
        base = torch.arange(2 * 1 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
        pred = base.transpose(-1, -2)
        target = base.transpose(-1, -2)
        self.assertFalse(pred.is_contiguous())
        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(loss.item(), -1.0, places=5)

    def test_restore_rng_handles_empty_cuda_state(self):
        generator = torch.Generator().manual_seed(7)
        saved = rng_state(generator)
        saved["cuda"] = []
        expected = (random.random(), np.random.rand(), torch.rand(1).item())
        restore_rng(saved, generator)
        actual = (random.random(), np.random.rand(), torch.rand(1).item())
        self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()
