import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from utils.training import TrainingRun

ROOT = Path(__file__).resolve().parents[1]


class MonitoringTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install requirements-monitoring.txt")
    def test_dashboard_example_and_empty_directory(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as folder, patch.dict(os.environ, EXPERIMENT_ROOT=folder):
            app = AppTest.from_file(str(ROOT / "dashboard.py")).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "30 / 30")
            app.selectbox[0].select("Current run").run()
            self.assertIn("Waiting", app.info[0].value)
            Path(folder, "history.json").write_text("[")
            app.run()
            self.assertTrue(app.warning)
            self.assertFalse(app.exception)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "Install requirements-monitoring.txt")
    def test_live_scalars_and_resume(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from types import SimpleNamespace

        with TemporaryDirectory() as folder:
            args = SimpleNamespace(tensorboard=True, resume=None, checkpoint_dir=folder,
                                   save_dir=folder)
            config = dict(trainer="test", patience=0, min_delta=0., image_size=32, epochs=2)

            def start():
                model = torch.nn.Linear(1, 1)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
                return TrainingRun(args, config, model, optimizer, scheduler, torch.Generator())

            run = start()
            for epoch in run.epochs():
                run.complete(0.75, 0.5)
                first = run.writer.log_dir
                events = EventAccumulator(first).Reload()
                self.assertEqual(events.Scalars("loss/train")[0].value, 0.75)
                break
            args.resume = Path(folder, "last.pth")
            run = start()
            for epoch in run.epochs():
                second = run.writer.log_dir
                run.complete(0.5, 0.25)
            self.assertNotEqual(first, second)
            events = EventAccumulator(second).Reload()
            self.assertEqual([(e.step, e.value) for e in events.Scalars("loss/validation")],
                             [(1, 0.5), (2, 0.25)])
            self.assertAlmostEqual(events.Scalars("optimizer/learning_rate")[0].value, 0.01)
