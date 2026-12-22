"""Restricted loading for inference from project training checkpoints."""
import math
import pickle
from pathlib import Path

import torch


def read_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Checkpoint file not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError, ValueError,
            IndexError, KeyError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError(f"Cannot read {path} as a weights-only checkpoint") from exc

    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a training checkpoint dictionary")
    return checkpoint


def validate_model(checkpoint, model, fallback_size=128):
    epoch = checkpoint.get("epoch")
    loss = checkpoint.get("val_loss")
    size = checkpoint.get("image_size", fallback_size)
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Expected a nonnegative integer epoch")
    if type(loss) not in (int, float) or not math.isfinite(loss):
        raise ValueError("Expected a finite val_loss")
    if type(size) is not int or not 16 <= size <= 2048:
        raise ValueError("Expected image_size between 16 and 2048 pixels")

    state = checkpoint.get("model_state_dict")
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Missing or incompatible model_state_dict keys")
    for name, target in expected.items():
        value = state[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.shape != target.shape
                or value.dtype != target.dtype):
            raise ValueError(f"Incompatible tensor for {name}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite values in {name}")
    return {"epoch": epoch, "val_loss": loss, "image_size": size}


def load_checkpoint(path, model, fallback_size=128):
    checkpoint = read_checkpoint(path)
    metadata = validate_model(checkpoint, model, fallback_size)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return metadata
