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


class RunRecordsTests(unittest.TestCase):
    def test_manifest_tracks_input_changes(self):
        from utils.dataset import NeuromorphicEncryptionDataset
        from utils.reproducibility import split_manifest

        splits = NeuromorphicEncryptionDataset(image_size=32).split()
        before = split_manifest(*splits)
        self.assertEqual(before, split_manifest(*splits))
        splits[0].images[0][0, 0] += 1
        after = split_manifest(*splits)
        self.assertNotEqual(before["train"], after["train"])
        self.assertEqual(before["validation"], after["validation"])

    def test_history_preserves_precision_and_rejects_nonfinite_losses(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from utils.reproducibility import write_history

        with TemporaryDirectory() as directory:
            write_history(directory, [1 / 3], [-0.5])
            with self.assertRaises(ValueError):
                write_history(directory, [1 / 3, float("nan")], [-0.5, 0])
            history = json.loads((Path(directory) / "history.json").read_text())
            self.assertEqual(history, [{"epoch": 1, "train_loss": 1 / 3, "val_loss": -0.5}])
