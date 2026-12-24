"""Epoch-boundary recovery and validation-based model selection."""
import json
import math
from pathlib import Path
import random
from tempfile import mkdtemp

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.checkpoint import load_checkpoint, read_checkpoint, validate_model
from utils.evaluation import report, score
from utils.reproducibility import write_history


def add_controls(parser):
    parser.add_argument("--resume", help="Restore a trusted last.pth from this run")
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many stale validation epochs (0 disables)")
    parser.add_argument("--min-delta", type=float, default=0.0,
                        help="Minimum validation loss decrease to reset patience")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate the validation winner on held-out sources")
    parser.add_argument("--tensorboard", action="store_true",
                        help="Stream epoch metrics to the output directory under tensorboard/")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 0 or not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("Use positive epochs and nonnegative patience and finite min-delta")
    return args


def save_atomic(path, state):
    temporary = path.with_suffix(".pth.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def rng_state(generator):
    name, keys, pos, cached, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, cached, value),
                cpu=torch.get_rng_state(), shuffle=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    generator.set_state(state["shuffle"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


class TrainingRun:
    def __init__(self, args, config, model, optimizer, scheduler, generator):
        self.log_events = getattr(args, "tensorboard", False)
        self.writer = None
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.generator = generator
        self.directory = Path(args.checkpoint_dir)
        self.outputs = Path(args.save_dir)
        self.train, self.val = [], []
        self.best = None
        self.anchor = math.inf
        self.stale = 0
        if args.resume:
            self.restore(args.resume)
        self.outputs.joinpath("run_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def restore(self, path):
        state = read_checkpoint(path)
        required = {"best", "rng", "scheduler_state_dict", "optimizer_state_dict",
                    "train", "val", "epoch", "val_loss"}
        if not required.issubset(state):
            raise ValueError("Resume requires a full last.pth checkpoint")
        if state.get("config") != self.config:
            raise ValueError("Resume settings or data differ from the original run")
        train, val = state["train"], state["val"]
        best = state["best"]
        if (not val or len(train) != len(val) or len(val) != state["epoch"] + 1
                or len(val) > self.config["epochs"] or val[-1] != state["val_loss"]
                or not all(math.isfinite(x) for x in train + val)
                or best["epoch"] != val.index(min(val)) or best["val_loss"] != min(val)):
            raise ValueError("Inconsistent checkpoint history")
        validate_model(best, self.model)
        validate_model(state, self.model)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.train, self.val, self.best = train, val, best
        for loss in val:
            self.track(loss)
        restore_rng(state["rng"], self.generator)
        save_atomic(self.directory / "best_model.pth", best)
        write_history(self.outputs, train, val)
        print(f"Restored {len(val)} completed epochs")

    def track(self, loss):
        if loss < self.anchor - self.config["min_delta"]:
            self.anchor, self.stale = loss, 0
        else:
            self.stale += 1

    def epochs(self):
        if self.log_events:
            from torch.utils.tensorboard import SummaryWriter

            root = self.outputs / "tensorboard"
            root.mkdir(exist_ok=True)
            directory = mkdtemp(prefix=f"{self.config['trainer']}-", dir=root)
            self.writer = SummaryWriter(directory)
            print(f"TensorBoard run: {directory}")
        try:
            if self.writer:
                for step, losses in enumerate(zip(self.train, self.val, strict=True), 1):
                    self.log_losses(step, *losses)
                self.writer.flush()
            while len(self.val) < self.config["epochs"]:
                patience = self.config["patience"]
                if patience and self.stale >= patience:
                    print(f"Early stopping after {len(self.val)} epochs")
                    break
                self.epoch_lr = self.optimizer.param_groups[0]["lr"]
                yield len(self.val)
        finally:
            if self.writer:
                self.writer.close()
                self.writer = None

    def log_losses(self, step, train_loss, val_loss):
        self.writer.add_scalar("loss/train", train_loss, step)
        self.writer.add_scalar("loss/validation", val_loss, step)

    def snapshot(self):
        return dict(config=self.config, epoch=len(self.val) - 1,
                    model_state_dict=self.model.state_dict(),
                    val_loss=self.val[-1], image_size=self.config["image_size"])

    def complete(self, train_loss, val_loss):
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError("Non-finite loss; retaining previous checkpoint")
        self.train.append(train_loss)
        self.val.append(val_loss)
        self.track(val_loss)
        state = self.snapshot()
        if self.best is None or val_loss < self.best["val_loss"]:
            weights = {k: v.detach().to("cpu", copy=True)
                       for k, v in state["model_state_dict"].items()}
            self.best = dict(state, model_state_dict=weights)
            save_atomic(self.directory / "best_model.pth", self.best)
        save_atomic(self.directory / "last.pth", dict(
            state, optimizer_state_dict=self.optimizer.state_dict(),
            scheduler_state_dict=self.scheduler.state_dict(), rng=rng_state(self.generator),
            train=self.train, val=self.val, best=self.best))
        write_history(self.outputs, self.train, self.val)
        if self.writer:
            step = len(self.val)
            self.log_losses(step, train_loss, val_loss)
            self.writer.add_scalar("optimizer/learning_rate", self.epoch_lr, step)
            self.writer.flush()

    def finish(self, test, device, evaluate):
        save_atomic(self.directory / "final_model.pth", dict(
            self.snapshot(), optimizer_state_dict=self.optimizer.state_dict()))
        if evaluate:
            load_checkpoint(self.directory / "best_model.pth", self.model)
            self.model.eval()
            rows = []
            with torch.inference_mode():
                for inputs, targets in DataLoader(test, batch_size=self.config["batch_size"]):
                    predictions = self.model(inputs.to(device)).cpu()
                    for target, prediction in zip(targets, predictions, strict=True):
                        metrics = score(target[0].numpy(), prediction[0].numpy())
                        rows.append(dict(sample=len(rows), **metrics))
            report(rows, self.outputs / "test", best_epoch=self.best["epoch"] + 1,
                   split=self.config["splits"]["test"], seed=self.config["seed"])
