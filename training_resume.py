"""Atomic, epoch-boundary recovery of raw training weights and optimizer state."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import torch
import numpy as np

from model import MODEL_VERSION, strip_removed_parameters
from ema import TRAINING_PROTOCOL_VERSION, original_module


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def save_training_state(path, model, optimizer, scheduler, scaler, ema, loaders,
                        config, epoch, best_val, best_val_epoch, patience_count):
    path = Path(path)
    numpy_state = np.random.get_state()
    payload = {
        "format": "full-training-state-v1", "model_version": MODEL_VERSION,
        "training_protocol_version": TRAINING_PROTOCOL_VERSION,
        "config": asdict(config), "epoch": int(epoch),
        "raw_model": original_module(model).state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": None if ema is None else {"decay": ema.decay, "updates": ema.updates, "shadow": ema.shadow},
        "best_val": float(best_val), "best_val_epoch": int(best_val_epoch),
        "patience_count": int(patience_count),
        "rng": {
            "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loaders": [loader.generator.get_state() if loader.generator is not None else None for loader in loaders],
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(_to_cpu(payload), temporary)
    temporary.replace(path)


def load_training_state(path, model, optimizer, scheduler, scaler, ema, loaders, config):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "full-training-state-v1" or payload.get("model_version") != MODEL_VERSION:
        raise ValueError("A full training-state checkpoint from this model is required to resume.")
    if payload.get("training_protocol_version") != TRAINING_PROTOCOL_VERSION:
        raise ValueError("Training protocol version differs from the saved run.")
    if payload["config"] != asdict(config):
        raise ValueError("Resume configuration differs from the saved training configuration.")
    if (ema is None) != (payload["ema"] is None):
        raise ValueError("EMA configuration mismatch.")
    original_module(model).load_state_dict(strip_removed_parameters(payload["raw_model"])[0], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload["scaler"] is not None:
        scaler.load_state_dict(payload["scaler"])
    if ema is not None:
        ema.decay = payload["ema"]["decay"]
        ema.updates = payload["ema"]["updates"]
        for key, tensor in payload["ema"]["shadow"].items():
            ema.shadow[key].copy_(tensor)
    rng = payload["rng"]
    random.setstate(rng["python"])
    np_state = rng["numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    if len(loaders) != len(rng["loaders"]):
        raise ValueError("Data loader count differs from the saved run.")
    for loader, state in zip(loaders, rng["loaders"]):
        if state is not None:
            if loader.generator is None:
                raise ValueError("Resuming needs the same explicit DataLoader generators.")
            loader.generator.set_state(state)
    return payload


def reconcile_saved_outputs(run_dir: Path, completed_epoch: int) -> None:
    """Discard only log lines newer than the committed training state.

    A crash can occur between saving an evaluation model and committing the
    epoch's full state. Rebuild best_model from the committed best epoch in main.
    Preserve interrupted log tails as evidence instead of overwriting them.
    """
    history = run_dir / "epoch_metrics.jsonl"
    if not history.exists():
        return
    committed, interrupted = [], []
    for line in history.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            destination = committed if int(record["epoch"]) <= completed_epoch else interrupted
        except (json.JSONDecodeError, KeyError, ValueError):
            destination = interrupted
        destination.append(line)
    if interrupted:
        with (run_dir / "interrupted_epoch_records.jsonl").open("a", encoding="utf-8") as output:
            output.write("\n".join(interrupted) + "\n")
    history.write_text("\n".join(committed) + ("\n" if committed else ""), encoding="utf-8")


def verify_resume_source(run_dir: Path, project_root: Path) -> None:
    metadata = json.loads((run_dir / "model_info.json").read_text(encoding="utf-8"))
    for name, expected in metadata["source_sha256"].items():
        if hashlib.sha256((project_root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed since this run began: {name}. Refusing silent resume with different code.")
