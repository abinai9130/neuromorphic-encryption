import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utils.checkpoint import load_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.pth"
        self.model = torch.nn.Linear(3, 2)
        self.state = torch.nn.Linear(3, 2).state_dict()
        self.data = dict(epoch=2, val_loss=-0.2, model_state_dict=self.state)

    def test_legacy_checkpoint_and_restricted_loader(self):
        torch.save(self.data, self.path)
        with patch("torch.load", wraps=torch.load) as loader:
            metadata = load_checkpoint(self.path, self.model, 64)
            loader.assert_called_once_with(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(metadata, dict(epoch=2, val_loss=-0.2, image_size=64))
        self.assertTrue(torch.equal(self.model.weight, self.state["weight"]))

    def test_missing_corrupt_and_unsupported(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            load_checkpoint(self.path, self.model)
        self.path.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "weights-only"):
            load_checkpoint(self.path, self.model)
        torch.save(self.model, self.path)
        with self.assertRaisesRegex(ValueError, "weights-only"):
            load_checkpoint(self.path, self.model)

    def test_bad_metadata(self):
        for field, value in (("epoch", True), ("epoch", -1), ("val_loss", float("nan")),
                             ("image_size", 0), ("image_size", 2049)):
            with self.subTest(field=field, value=value):
                torch.save({**self.data, field: value}, self.path)
                with self.assertRaisesRegex(ValueError, field):
                    load_checkpoint(self.path, self.model)

    def test_invalid_state_leaves_model_unchanged(self):
        before = self.model.weight.detach().clone()
        for state in ({}, {**self.state, "extra": torch.ones(1)},
                      {**self.state, "bias": torch.ones(3)},
                      {**self.state, "bias": torch.ones(2).double()},
                      {**self.state, "bias": torch.full((2,), float("inf"))}):
            torch.save({**self.data, "model_state_dict": state}, self.path)
            with self.assertRaises(ValueError):
                load_checkpoint(self.path, self.model)
            self.assertTrue(torch.equal(before, self.model.weight))
