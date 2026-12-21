import random
import unittest

import numpy as np
import torch

from utils.reproducibility import seed_training


class TrainingSeedTests(unittest.TestCase):
    def test_repeatable_training_streams(self):
        def sample(seed):
            generator = seed_training(seed)
            model = torch.nn.Linear(3, 1)
            order = torch.randperm(20, generator=generator)
            return random.random(), np.random.rand(), model.weight.tolist(), order.tolist()

        original = sample(17)
        changed = sample(18)
        for a, b in zip(original, changed):
            self.assertNotEqual(a, b)
        self.assertEqual(original, sample(17))
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_invalid_seeds(self):
        for seed in (-1, 2**32):
            with self.assertRaises(ValueError):
                seed_training(seed)
