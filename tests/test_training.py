import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset

from utils.reproducibility import seed_training
from utils.training import TrainingRun


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(epochs=5, patience=2, min_delta=0.1, image_size=16,
                           seed=17, batch_size=2, splits={"test": {"samples": 3}})

    def run_state(self, resume=False):
        args = SimpleNamespace(checkpoint_dir=self.root, save_dir=self.root,
                               resume=self.root / "last.pth" if resume else None)
        generator = seed_training(17)
        model = torch.nn.Conv2d(1, 1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 5)
        return TrainingRun(args, self.config, model, optimizer, scheduler, generator)

    def test_resume_recovers_state_and_patience(self):
        run = self.run_state()
        for loss in (1., 0.95):
            run.optimizer.zero_grad()
            run.model.weight.sum().backward()
            run.optimizer.step()
            run.scheduler.step()
            run.complete(1., loss)

        def draws(r):
            return (random.random(), np.random.rand(), torch.rand(1).item(),
                    torch.randperm(20, generator=r.generator).tolist())

        expected = draws(run)
        restored = self.run_state(True)
        self.assertEqual(expected, draws(restored))
        self.assertEqual(run.scheduler.state_dict(), restored.scheduler.state_dict())
        torch.testing.assert_close(run.optimizer.state_dict(), restored.optimizer.state_dict())
        self.assertEqual(restored.stale, 1)
        for epoch in restored.epochs():
            self.assertEqual(epoch, 2)
            restored.complete(1., 1.2)
        self.assertEqual(len(restored.val), 3)
        self.assertEqual(restored.best["epoch"], 1)
        self.assertEqual(list(self.run_state(True).epochs()), [])

    def test_mismatched_resume_leaves_config_intact(self):
        self.run_state().complete(1., 1.)
        self.config["seed"] = 18
        with self.assertRaisesRegex(ValueError, "settings"):
            self.run_state(True)
        self.assertEqual(json.loads((self.root / "run_config.json").read_text())["seed"], 17)

    def test_test_split_only_scores_validation_winner(self):
        run = self.run_state()
        with torch.no_grad():
            run.model.weight.zero_()
            run.model.bias.fill_(0.25)
            run.complete(1., 0.1)
            run.model.bias.fill_(0.75)
            run.complete(1., 0.2)
        run.finish(None, "cpu", False)
        self.assertFalse((self.root / "test").exists())
        images = torch.zeros(3, 1, 16, 16)
        run.finish(TensorDataset(images, images), "cpu", True)
        summary = json.loads((self.root / "test/summary.json").read_text())
        self.assertEqual(summary["pairs"], 3)
        self.assertEqual(summary["best_epoch"], 1)
        self.assertAlmostEqual(summary["psnr_db"]["mean"], -20 * np.log10(0.25))
        final = torch.load(self.root / "final_model.pth", weights_only=True)
        self.assertEqual(final["model_state_dict"]["bias"].item(), 0.75)
