"""EMA training utilities for the unified imputation model."""
from __future__ import annotations

from contextlib import contextmanager

import torch


TRAINING_PROTOCOL_VERSION = "1.0-ema"


def original_module(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


class ModelEMA:
    """Average parameters after successful optimizer steps; copy model buffers.

    Warm up the effective decay so early random weights are not overrepresented.
    Evaluation/checkpoint saving uses the same averaged weights inside apply().
    The optimizer always owns the original (unaveraged) parameters.
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be between 0 and 1, exclusively.")
        self.decay = float(decay)
        self.updates = 0
        model = original_module(model)
        self.parameter_names = set(dict(model.named_parameters()))
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for key, value in original_module(model).state_dict().items():
            if key in self.parameter_names and value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1.0 - decay)
            else:
                self.shadow[key].copy_(value)

    @contextmanager
    def apply(self, model: torch.nn.Module):
        model = original_module(model)
        backup = {key: value.detach().clone() for key, value in model.state_dict().items()}
        try:
            model.load_state_dict(self.shadow, strict=True)
            yield
        finally:
            model.load_state_dict(backup, strict=True)
