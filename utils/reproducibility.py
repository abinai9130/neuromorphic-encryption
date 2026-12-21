"""Shared training randomness and run metadata."""
import json
import os
from pathlib import Path
import platform
import random

import numpy as np
import PIL
import torch


def seed_training(seed):
    """Seed before creating data, models or CUDA contexts."""
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be between 0 and 4294967295")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU and all CUDA devices
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


def record_run(directory, trainer, device, optimizer, scheduler, **settings):
    group = optimizer.param_groups[0]
    config = {
        **settings,
        "trainer": trainer,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "optimizer": type(optimizer).__name__,
        "lr": group["lr"],
        "weight_decay": group["weight_decay"],
        "scheduler": type(scheduler).__name__,
        "eta_min": scheduler.eta_min,
    }
    path = Path(directory) / "run_config.json"
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return config
