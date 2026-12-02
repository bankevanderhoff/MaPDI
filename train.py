"""Training entrypoint aligned with the GRIN imputation protocols.

This script trains the ADR-inspired graph imputer with the GRIN-style setup for
air-quality, traffic, and local chlorophyll datasets:

- official GRIN air-quality datasets (`full437.h5` / `small36.h5`)
- official DCRNN/GRIN traffic datasets (`metr_la.h5` / `pems_bay.h5`)
- local Bohai/South China Sea chlorophyll CSV datasets with GRIN-style synthetic masks
- GRIN evaluation mask semantics
- sliding-window imputation evaluation with overlapping-window aggregation
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time
from typing import Optional

import torch
import numpy as np
from torch.utils.data import DataLoader

from lib.grin_datasets import (
    DATASET_PROTOCOLS,
    GrinWindowDataset,
    build_air_splits,
    build_sequential_splits,
    compute_grin_metrics,
    ensure_list,
    expand_time_indices,
    fit_global_scaler,
    load_prepared_dataset,
    prepare_grin_datasets,
)
from model import MODEL_VERSION, CausalADRImputer, strip_removed_parameters
from phio_loss import PHIOLoss
from ema import ModelEMA, TRAINING_PROTOCOL_VERSION
from training_resume import save_training_state, load_training_state, reconcile_saved_outputs, verify_resume_source


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "Dataset"
EXPERIMENT_ROOT = PROJECT_ROOT / "runs"
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARG_DEFAULTS = {
    "dataset_name": "air36",
    "mode": "train",
    "prepare_only": False,
    "force_prepare": False,
    "batch_size": 32,
    "epochs": 100,
    "patience": 25,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "grad_clip_norm": 5.0,
    "whiten_prob": 0.05,
    "ema_decay": 0.995,
    "pin_memory": False,
    "persistent_workers": False,
    "cpu_threads": 1,
    "allow_tf32": True,
    "cudnn_benchmark": False,
    "adam_foreach": False,
    "train_mask_point_ratio": 1.0,
    "train_mask_short_block_ratio": 0.0,
    "train_mask_long_block_ratio": 0.0,
    "train_mask_short_block_min": 2,
    "train_mask_short_block_max": 4,
    "train_mask_long_block_min": 5,
    "train_mask_long_block_max": None,
    "val_len": 0.1,
    "in_sample": False,
    "aggregate_by": ["mean"],
    "num_weeks": 1,
    "num_days": 1,
    "week_unit": None,
    "day_unit": None,
    "k_order": 3,
    "temporal_kernel": 3,
    "hidden_channels": 64,
    "hidden_dim": 64,
    "k_neighbors": 10,
    "dropout": 0.1,
    "scheduler_tmax": None,
    "scheduler_eta_min": 1e-4,
    "seed": 3210,
    "checkpoint": None,
    "resume": None,
    "save_resume_state": True,
    "max_epochs_per_process": 0,
    "experiment_root": str(EXPERIMENT_ROOT),
    "run_name": None,
    "num_workers": 0,
    "device": DEFAULT_DEVICE,
    "amp": True,
    "amp_dtype": "bf16",
    "torch_compile": False,
    "compile_mode": "default",
    "phio_lambda_pde": 0.05,
    "phio_lambda_init": 0.0,
    "ablation_variant": "full",
    "train_mask_historical_prob": 0.0,
    "train_mask_replay_prob": 0.0,
    "max_train_samples": 0,
    "adr_diffusion_init": 0.15,
    "adr_advection_init": 0.10,
    "adr_reaction_init": 0.20,
    "adr_source_sink_init": 0.08,
    "adr_causal_temperature": 0.7,
    "adr_static_graph_weight": 0.35,
    "dual_fusion_init": 0.55,
    "edge_beta_init": 0.0,
    "edge_gamma_init": 0.0,
    "edge_halfcount": 0.05,
    "reliability_enabled": True,
    "phio_lambda_physics": 0.0,
    "phio_lambda_data": 0.0,
    "phio_lambda_gate": 0.0,
    "phio_lambda_reliability": 0.0,
    "gate_temperature": 0.5,
}
CONFIG_KEY_ALIASES = {
    "dataset-name": "dataset_name",
    "learning_rate": "lr",
    "random_seed": "seed",
}


@dataclass
class TrainConfig:
    dataset_name: str
    batch_size: int
    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    whiten_prob: float
    train_mask_point_ratio: float
    train_mask_short_block_ratio: float
    train_mask_long_block_ratio: float
    train_mask_short_block_min: int
    train_mask_short_block_max: int
    train_mask_long_block_min: int
    train_mask_long_block_max: Optional[int]
    val_len: float
    in_sample: bool
    aggregate_by: list[str]
    num_weeks: int
    num_days: int
    week_unit: int
    day_unit: int
    k_order: int
    temporal_kernel: int
    hidden_channels: int
    hidden_dim: int
    k_neighbors: int
    dropout: float
    scheduler_tmax: int
    scheduler_eta_min: float
    random_seed: int
    phio_lambda_pde: float
    adr_diffusion_init: float
    adr_advection_init: float
    adr_reaction_init: float
    adr_source_sink_init: float
    adr_causal_temperature: float
    adr_static_graph_weight: float
    dual_fusion_init: float
    amp: bool
    amp_dtype: str
    torch_compile: bool
    compile_mode: str
    ema_decay: float = 0.995
    pin_memory: bool = False
    persistent_workers: bool = False
    cpu_threads: Optional[int] = None
    allow_tf32: bool = False
    cudnn_benchmark: bool = False
    num_workers: int = 0
    adam_foreach: Optional[bool] = None
    save_resume_state: bool = False
    ablation_variant: str = "full"
    phio_lambda_init: float = 0.0
    train_mask_historical_prob: float = 0.0
    train_mask_replay_prob: float = 0.0
    max_train_samples: int = 0
    edge_beta_init: float = 0.0
    edge_gamma_init: float = 0.0
    edge_halfcount: float = 0.05
    reliability_enabled: bool = True
    phio_lambda_physics: float = 0.0
    phio_lambda_data: float = 0.0
    phio_lambda_gate: float = 0.0
    phio_lambda_reliability: float = 0.0
    gate_temperature: float = 0.5


def load_config_payload(path_str: str) -> dict:
    path = Path(path_str)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")

    normalized = {}
    for raw_key, value in payload.items():
        key = CONFIG_KEY_ALIASES.get(raw_key, raw_key)
        key = key.replace("-", "_")
        if key not in ARG_DEFAULTS:
            raise KeyError(f"Unsupported config key {raw_key!r} in {path}")
        normalized[key] = value

    if "aggregate_by" in normalized:
        normalized["aggregate_by"] = ensure_list(normalized["aggregate_by"])
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Train ADR graph imputer {MODEL_VERSION} under the GRIN imputation protocol.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset-name", choices=sorted(DATASET_PROTOCOLS.keys()), default=None)
    parser.add_argument("--mode", choices=["prepare", "train", "eval"], default=None)
    parser.add_argument("--prepare-only", action="store_true", default=None)
    parser.add_argument("--force-prepare", action="store_true", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--whiten-prob", type=float, default=None)
    parser.add_argument("--ema-decay", type=float, default=None, help="EMA decay in (0, 1); default 0.995.")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--allow-tf32", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--adam-foreach", action=argparse.BooleanOptionalAction, default=None,
                        help="Override Adam's foreach implementation; disable to avoid a native multi-tensor crash.")
    parser.add_argument("--train-mask-point-ratio", type=float, default=None)
    parser.add_argument("--train-mask-short-block-ratio", type=float, default=None)
    parser.add_argument("--train-mask-long-block-ratio", type=float, default=None)
    parser.add_argument("--train-mask-short-block-min", type=int, default=None)
    parser.add_argument("--train-mask-short-block-max", type=int, default=None)
    parser.add_argument("--train-mask-long-block-min", type=int, default=None)
    parser.add_argument("--train-mask-long-block-max", type=int, default=None)
    parser.add_argument("--val-len", type=float, default=None)
    parser.add_argument("--in-sample", action="store_true", default=None)
    parser.add_argument("--aggregate-by", nargs="+", default=None)
    parser.add_argument("--num-weeks", type=int, default=None)
    parser.add_argument("--num-days", type=int, default=None)
    parser.add_argument("--week-unit", type=int, default=None)
    parser.add_argument("--day-unit", type=int, default=None)
    parser.add_argument("--k-order", type=int, default=None)
    parser.add_argument("--temporal-kernel", type=int, default=None)
    parser.add_argument("--hidden-channels", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--k-neighbors", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--scheduler-tmax", type=int, default=None)
    parser.add_argument("--scheduler-eta-min", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Full last_training_state.pt from this run.")
    parser.add_argument("--save-resume-state", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-epochs-per-process", type=int, default=None,
                        help="Commit full state and exit 75 after this many epochs; 0 disables segmentation.")
    parser.add_argument("--experiment-root", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile-mode", choices=["default", "reduce-overhead", "max-autotune"], default=None)
    parser.add_argument("--phio-lambda-pde", type=float, default=None)
    parser.add_argument("--ablation-variant", type=str, default=None,
                        help="Ablation variant implemented in ablations.py; 'full' trains the frozen model.")
    parser.add_argument("--phio-lambda-init", type=float, default=None,
                        help="Weight of the initial-completion supervision term.")
    parser.add_argument("--train-mask-historical-prob", type=float, default=None,
                        help="Probability of using another training window's raw missing pattern as targets.")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Windows sampled per epoch; 0 uses every training window.")
    parser.add_argument("--train-mask-replay-prob", type=float, default=None,
                        help="Probability of drawing the target mask with this dataset's evaluation-mask process.")
    parser.add_argument("--adr-diffusion-init", type=float, default=None)
    parser.add_argument("--adr-advection-init", type=float, default=None)
    parser.add_argument("--adr-reaction-init", type=float, default=None)
    parser.add_argument("--adr-source-sink-init", type=float, default=None)
    parser.add_argument("--adr-causal-temperature", type=float, default=None)
    parser.add_argument("--adr-static-graph-weight", type=float, default=None)
    parser.add_argument("--dual-fusion-init", type=float, default=None)
    parser.add_argument("--edge-beta-init", type=float, default=None,
                        help="Initial weight of the co-visibility edge term; 0 disables the additive log-co-visibility term.")
    parser.add_argument("--edge-gamma-init", type=float, default=None,
                        help="Initial weight of the post-softmax co-visibility shrinkage.")
    parser.add_argument("--reliability-enabled", action=argparse.BooleanOptionalAction, default=None,
                        help="Predict each branch's local error and feed it to the fusion gate.")
    parser.add_argument("--edge-halfcount", type=float, default=None,
                        help="Fraction of the window at which the edge-support factor reaches 1/2.")
    parser.add_argument("--phio-lambda-physics", type=float, default=None)
    parser.add_argument("--phio-lambda-data", type=float, default=None)
    parser.add_argument("--phio-lambda-gate", type=float, default=None)
    parser.add_argument("--phio-lambda-reliability", type=float, default=None)
    parser.add_argument("--gate-temperature", type=float, default=None)

    parsed = parser.parse_args()
    merged = dict(ARG_DEFAULTS)
    if parsed.config:
        merged.update(load_config_payload(parsed.config))
    for key, value in vars(parsed).items():
        if key == "config":
            continue
        if value is not None:
            merged[key] = value
    merged["aggregate_by"] = ensure_list(merged["aggregate_by"])
    merged["config"] = parsed.config
    return argparse.Namespace(**merged)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(amp_dtype_name: str) -> torch.dtype:
    normalized = str(amp_dtype_name).lower()
    if normalized == "bf16":
        return torch.bfloat16
    if normalized == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported AMP dtype: {amp_dtype_name!r}")


def resolve_amp_runtime(
    device: torch.device,
    amp_enabled: bool,
    amp_dtype_name: str,
) -> tuple[bool, torch.dtype]:
    amp_dtype = resolve_amp_dtype(amp_dtype_name)
    use_amp = bool(amp_enabled) and device.type == "cuda"
    if (
        use_amp
        and amp_dtype == torch.bfloat16
        and hasattr(torch.cuda, "is_bf16_supported")
        and not torch.cuda.is_bf16_supported()
    ):
        print("Requested bf16 AMP, but this CUDA device does not support bf16. Running without AMP.")
        use_amp = False
    return use_amp, amp_dtype


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    # torch.compile wraps the original module in OptimizedModule and prefixes
    # state_dict keys with "_orig_mod". Save/load through the underlying module
    # so checkpoints stay compatible with both compiled and eager execution.
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def maybe_enable_torch_compile(
    model: torch.nn.Module,
    enabled: bool,
    mode: str,
) -> tuple[torch.nn.Module, bool]:
    if not enabled:
        return model, False
    if not hasattr(torch, "compile"):
        print("torch.compile is unavailable in this PyTorch build. Continuing without compilation.")
        return model, False
    if shutil.which("cl") is None and Path.cwd().drive:
        print("torch.compile requested, but no supported C/C++ compiler was found on this host. Continuing without compilation.")
        return model, False
    try:
        dynamo = importlib.import_module("torch._dynamo")
        dynamo.config.suppress_errors = True
    except Exception:
        pass
    try:
        backend = os.environ.get("TORCH_COMPILE_BACKEND", "inductor")
        compiled_model = torch.compile(model, mode=mode, backend=backend)
        print(
            f"Enabled torch.compile with mode={mode}, backend={backend}. "
            "Unsupported graph segments will fall back to eager."
        )
        return compiled_model, True
    except Exception as exc:
        print(f"torch.compile setup failed ({exc}). Continuing without compilation.")
        return model, False


def build_model(num_nodes: int, window: int, config: TrainConfig) -> torch.nn.Module:
    return CausalADRImputer(
        c_in=1,
        c_out=config.hidden_channels,
        num_nodes=num_nodes,
        week=config.num_weeks * window,
        day=config.num_days * window,
        recent=window,
        K=config.k_order,
        Kt=config.temporal_kernel,
        imputation_steps=window,
        hidden_dim=config.hidden_dim,
        k_neighbors=config.k_neighbors,
        dropout=config.dropout,
        adr_diffusion_init=config.adr_diffusion_init,
        adr_advection_init=config.adr_advection_init,
        adr_reaction_init=config.adr_reaction_init,
        adr_source_sink_init=config.adr_source_sink_init,
        adr_causal_temperature=config.adr_causal_temperature,
        adr_static_graph_weight=config.adr_static_graph_weight,
        dual_fusion_init=config.dual_fusion_init,
        week_unit=config.week_unit,
        day_unit=config.day_unit,
        edge_beta_init=config.edge_beta_init,
        edge_gamma_init=config.edge_gamma_init,
        edge_halfcount=config.edge_halfcount,
        reliability_enabled=config.reliability_enabled,
    )


def build_loss(config: TrainConfig) -> PHIOLoss:
    return PHIOLoss(
        lambda_prior=config.phio_lambda_pde,
        lambda_init=config.phio_lambda_init,
        lambda_physics=config.phio_lambda_physics,
        lambda_data=config.phio_lambda_data,
        lambda_gate=config.phio_lambda_gate,
        lambda_reliability=config.phio_lambda_reliability,
        gate_temperature=config.gate_temperature,
    )


def collate_window_batch(batch):
    fields = list(zip(*batch))
    tensors = [torch.stack(field, dim=0) for field in fields[:-1]]
    starts = torch.stack(fields[-1], dim=0)
    return (*tensors, starts)


def masked_smooth_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask > 0
    if not torch.any(valid):
        return prediction.sum() * 0.0
    return torch.nn.functional.smooth_l1_loss(prediction[valid], target[valid], beta=0.5, reduction="mean")


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    loss_fn: PHIOLoss,
    device: torch.device,
    supports: torch.Tensor,
    grad_clip_norm: float,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[ModelEMA] = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = []
    recon_loss = []
    init_loss = []
    gate_mean = []
    gate_std = []
    gate_pos_std = []
    edge_beta_values = []
    edge_gamma_values = []
    input_missing = []
    target_missing = []
    use_amp = bool(amp_enabled) and device.type == "cuda"

    for batch in loader:
        (
            week,
            week_mask,
            day,
            day_mask,
            recent,
            recent_mask,
            target,
            target_mask,
            _starts,
        ) = batch
        week = week.to(device)
        week_mask = week_mask.to(device)
        day = day.to(device)
        day_mask = day_mask.to(device)
        recent = recent.to(device)
        recent_mask = recent_mask.to(device)
        target = target.to(device)
        target_mask = target_mask.to(device)
        input_missing.append(float(recent_mask.float().mean().cpu().item()))
        target_missing.append(float(target_mask.float().mean().cpu().item()))

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                prediction, _, _ = model(week, week_mask, day, day_mask, recent, recent_mask, supports)
                inner = unwrap_model(model)
                constructor = inner.physics_layer.graph_constructor
                edge_beta_values.append(float(constructor.edge_beta.detach().cpu().item()))
                edge_gamma_values.append(float(constructor.edge_gamma.detach().cpu().item()))
                init_prediction = getattr(inner, "_init_prediction", None)
                branch_predictions = getattr(inner, "_branch_predictions", None)
                branch_gate = getattr(inner, "_branch_gate", None)
                if branch_predictions is not None:
                    # pde_projection returns [B, N, W], the same layout as the
                    # target, so only the window axis is aligned here.
                    branch_predictions = tuple(p[..., -target.shape[-1]:] for p in branch_predictions)
                loss = loss_fn(
                    prediction,
                    target,
                    target_mask,
                    pde_prediction=getattr(inner, "_pde_prediction", None),
                    init_prediction=init_prediction,
                    branch_predictions=branch_predictions,
                    branch_gate=branch_gate[..., -target.shape[-1]:] if branch_gate is not None else None,
                    branch_reliability=getattr(inner, "_branch_reliability", None),
                )
                plain_loss = masked_smooth_l1(prediction, target, target_mask)
                if init_prediction is not None:
                    init_loss.append(float(masked_smooth_l1(init_prediction, target, target_mask).detach().cpu().item()))
                fusion_gate = getattr(inner.physics_layer, "last_fusion_gate", None)
                if fusion_gate is not None:
                    gate_mean.append(float(fusion_gate.detach().float().mean().cpu().item()))
                    gate_std.append(float(fusion_gate.detach().float().std().cpu().item()))
                    gate_pos_std.append(float(fusion_gate.detach().float().mean(1).std().cpu().item()))

            if is_train:
                optimizer_updated = True
                if scaler is not None and scaler.is_enabled():
                    previous_scale = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer_updated = scaler.get_scale() >= previous_scale
                else:
                    loss.backward()
                    if grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                if ema is not None and optimizer_updated:
                    ema.update(model)

        total_loss.append(float(loss.detach().cpu().item()))
        recon_loss.append(float(plain_loss.detach().cpu().item()))

    return {
        "total_loss": float(np.mean(total_loss)) if total_loss else float("nan"),
        "recon_loss": float(np.mean(recon_loss)) if recon_loss else float("nan"),
        "init_loss": float(np.mean(init_loss)) if init_loss else float("nan"),
        "fusion_gate_mean": float(np.mean(gate_mean)) if gate_mean else float("nan"),
        "fusion_gate_std": float(np.mean(gate_std)) if gate_std else float("nan"),
        "fusion_gate_pos_std": float(np.mean(gate_pos_std)) if gate_pos_std else float("nan"),
        "edge_beta": float(np.mean(edge_beta_values)) if edge_beta_values else float("nan"),
        "edge_gamma": float(np.mean(edge_gamma_values)) if edge_gamma_values else float("nan"),
        "input_missing_rate": float(np.mean(input_missing)) if input_missing else float("nan"),
        "target_missing_rate": float(np.mean(target_missing)) if target_missing else float("nan"),
    }


def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    supports: torch.Tensor,
    mean: float,
    std: float,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    starts = []
    use_amp = bool(amp_enabled) and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            week, week_mask, day, day_mask, recent, recent_mask, _target, _target_mask, batch_starts = batch
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                prediction, _, _ = model(
                    week.to(device),
                    week_mask.to(device),
                    day.to(device),
                    day_mask.to(device),
                    recent.to(device),
                    recent_mask.to(device),
                    supports,
                )
            prediction = prediction.detach().to(dtype=torch.float32).cpu().numpy() * std + mean
            predictions.append(prediction.transpose(0, 2, 1))
            starts.append(batch_starts.numpy())
    return np.concatenate(predictions, axis=0), np.concatenate(starts, axis=0)


def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    dataset,
    sample_index: np.ndarray,
    selected_indices: np.ndarray,
    device: torch.device,
    supports: torch.Tensor,
    mean: float,
    std: float,
    aggregate_by: list[str],
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, dict[str, float]]:
    predictions, starts = collect_predictions(
        model,
        loader,
        device,
        supports,
        mean,
        std,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )
    if not np.array_equal(starts, sample_index[selected_indices]):
        raise RuntimeError("Prediction order does not match the selected sample indices.")
    metrics = {}
    for method in aggregate_by:
        metrics[method] = compute_grin_metrics(
            predictions=predictions,
            sample_index=sample_index,
            selected_indices=selected_indices,
            timestamps=dataset.timestamps,
            columns=dataset.node_ids,
            raw_values=dataset.raw_values,
            eval_mask=dataset.eval_mask,
            aggregate_by=method,
        )
    return metrics


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def save_model_source_snapshot(run_dir: Path) -> None:
    """Keep the exact implementation beside each new run's configuration."""
    source_files = (
        "model.py", "train.py", "phio_loss.py", "utils.py",
        "lib/__init__.py", "lib/grin_datasets.py", "ema.py",
        "training_resume.py",
        "runtime_launcher.py",
    )
    hashes = {}
    for relative_path in source_files:
        source = PROJECT_ROOT / relative_path
        destination = run_dir / "source" / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[relative_path] = hashlib.sha256(source.read_bytes()).hexdigest()
    save_json(run_dir / "model_info.json", {
        "model_version": MODEL_VERSION, "training_protocol_version": TRAINING_PROTOCOL_VERSION,
        "source_sha256": hashes,
    })


COMPATIBLE_CHECKPOINT_VERSIONS = {"1.0", "5.3-final", "5.0-dev"}


def load_model_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> dict:
    state = torch.load(path, map_location=device, weights_only=True)
    saved_version = state.get("model_version")
    if saved_version != MODEL_VERSION and saved_version not in COMPATIBLE_CHECKPOINT_VERSIONS:
        raise ValueError(
            f"Checkpoint {path} uses model_version={saved_version!r}; this implementation is {MODEL_VERSION!r}. "
            "Train this version from scratch, or evaluate the older checkpoint using its original source."
        )
    compatible, removed = strip_removed_parameters(state["model"])
    if removed:
        print(f"Checkpoint retains {len(removed)} parameter(s) removed in this version; dropped: {sorted(removed)}")
    unwrap_model(model).load_state_dict(compatible, strict=True)
    return state


def save_checkpoint_file(
    path: Path,
    model: torch.nn.Module,
    epoch: int,
    config: TrainConfig,
    *,
    train_stats: dict[str, float] | None = None,
    val_metrics: dict[str, dict[str, float]] | None = None,
    test_metrics: dict[str, dict[str, float]] | None = None,
    best_val_mae: float | None = None,
    evaluation_weights: str = "raw",
) -> None:
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "training_protocol_version": TRAINING_PROTOCOL_VERSION,
            "evaluation_weights": evaluation_weights,
            "model": unwrap_model(model).state_dict(),
            "epoch": int(epoch),
            "config": asdict(config),
            "train_stats": train_stats,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "best_val_mae": best_val_mae,
        },
        path,
    )


def print_metrics_block(tag: str, metrics_by_method: dict[str, dict[str, float]], aggregate_by: list[str]) -> None:
    for method in ensure_list(aggregate_by):
        metrics = metrics_by_method[method]
        print(
            f"[{tag}/{method}] test MAE={metrics['mae']:.6f} | MAPE={metrics['mape']:.6f} "
            f"| MSE={metrics['mse']:.6f} | MRE={metrics['mre']:.6f} "
            f"| SSIM={metrics['ssim']:.6f} | PCC={metrics['pcc']:.6f}"
        )


def build_train_config(args: argparse.Namespace, window: int) -> TrainConfig:
    # Every call site (train, smoke checks, audit scripts) may build its own
    # Namespace; fill any key it left out from the single defaults table so a
    # new config field never breaks an older caller.
    args = argparse.Namespace(**{**ARG_DEFAULTS, **vars(args)})
    metadata = load_prepared_dataset(DATASET_ROOT, args.dataset_name).metadata
    default_week_unit = int(metadata.get("default_week_unit", metadata.get("day_steps", window) * 7))
    default_day_unit = int(metadata.get("default_day_unit", metadata.get("day_steps", window)))
    config = TrainConfig(
        dataset_name=args.dataset_name,
        batch_size=args.batch_size or 32,
        epochs=args.epochs or 100,
        patience=args.patience,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        whiten_prob=args.whiten_prob,
        train_mask_point_ratio=args.train_mask_point_ratio,
        train_mask_short_block_ratio=args.train_mask_short_block_ratio,
        train_mask_long_block_ratio=args.train_mask_long_block_ratio,
        train_mask_short_block_min=args.train_mask_short_block_min,
        train_mask_short_block_max=args.train_mask_short_block_max,
        train_mask_long_block_min=args.train_mask_long_block_min,
        train_mask_long_block_max=args.train_mask_long_block_max,
        val_len=args.val_len,
        in_sample=args.in_sample,
        aggregate_by=list(args.aggregate_by),
        num_weeks=args.num_weeks,
        num_days=args.num_days,
        week_unit=args.week_unit or default_week_unit,
        day_unit=args.day_unit or default_day_unit,
        k_order=args.k_order,
        temporal_kernel=args.temporal_kernel,
        hidden_channels=args.hidden_channels,
        hidden_dim=args.hidden_dim,
        k_neighbors=args.k_neighbors,
        dropout=args.dropout,
        scheduler_tmax=args.scheduler_tmax or (args.epochs or 100),
        scheduler_eta_min=args.scheduler_eta_min,
        random_seed=args.seed,
        phio_lambda_pde=args.phio_lambda_pde,
        phio_lambda_init=args.phio_lambda_init,
        train_mask_historical_prob=args.train_mask_historical_prob,
        train_mask_replay_prob=args.train_mask_replay_prob,
        max_train_samples=args.max_train_samples,
        ablation_variant=args.ablation_variant,
        adr_diffusion_init=args.adr_diffusion_init,
        adr_advection_init=args.adr_advection_init,
        adr_reaction_init=args.adr_reaction_init,
        adr_source_sink_init=args.adr_source_sink_init,
        adr_causal_temperature=args.adr_causal_temperature,
        adr_static_graph_weight=args.adr_static_graph_weight,
        dual_fusion_init=args.dual_fusion_init,
        edge_beta_init=args.edge_beta_init,
        edge_gamma_init=args.edge_gamma_init,
        edge_halfcount=args.edge_halfcount,
        reliability_enabled=args.reliability_enabled,
        phio_lambda_physics=args.phio_lambda_physics,
        phio_lambda_data=args.phio_lambda_data,
        phio_lambda_gate=args.phio_lambda_gate,
        phio_lambda_reliability=args.phio_lambda_reliability,
        gate_temperature=args.gate_temperature,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        torch_compile=args.torch_compile,
        compile_mode=args.compile_mode,
        ema_decay=args.ema_decay,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        cpu_threads=args.cpu_threads,
        allow_tf32=args.allow_tf32,
        cudnn_benchmark=args.cudnn_benchmark,
        num_workers=args.num_workers,
        adam_foreach=args.adam_foreach,
        save_resume_state=args.save_resume_state,
    )
    if config.ablation_variant and config.ablation_variant != "full":
        # Single source of truth for a variant's knobs; the saved config.json
        # therefore records the values the run actually used.
        import ablations

        for key, value in ablations.config_overrides(config.ablation_variant).items():
            setattr(config, key, value)
    return config


def create_loaders(dataset_root: Path, config: TrainConfig, num_workers: int):
    prepared = load_prepared_dataset(dataset_root, config.dataset_name)
    window = int(prepared.metadata["window"])
    if prepared.metadata["split_mode"] == "air_months":
        sample_index, train_idxs, val_idxs, test_idxs = build_air_splits(
            prepared.timestamps,
            window=window,
            val_len=config.val_len,
            in_sample=config.in_sample,
            stride=1,
        )
    elif prepared.metadata["split_mode"] == "sequential":
        sample_index, train_idxs, val_idxs, test_idxs = build_sequential_splits(
            len(prepared.timestamps),
            window=window,
            val_len=config.val_len,
            test_len=float(prepared.metadata["test_len"]),
            stride=1,
        )
    else:
        raise ValueError(f"Unsupported split mode: {prepared.metadata['split_mode']}")

    train_visible_mask = np.ones(len(prepared.timestamps), dtype=np.uint8)
    if not config.in_sample and prepared.metadata["split_mode"] == "air_months":
        train_visible_mask[expand_time_indices(sample_index, test_idxs, window)] = 0

    train_time_indices = expand_time_indices(sample_index, train_idxs, window)
    mean, std = fit_global_scaler(prepared.values, prepared.training_mask, train_time_indices)

    from lib.mask_replay import MaskReplaySpec

    mask_replay_spec = MaskReplaySpec.from_metadata(prepared.metadata)
    if config.train_mask_replay_prob > 0 and mask_replay_spec.p_fault <= 0 and mask_replay_spec.p_noise <= 0:
        # AIR/AIR36 evaluation masks are shifted real outages, not samples of a
        # generator; train_mask_historical_prob is their replay equivalent.
        raise ValueError(
            f"{config.dataset_name} has no synthetic evaluation-mask process to replay; "
            "use train_mask_historical_prob instead."
        )
    train_dataset = GrinWindowDataset(
        prepared,
        sample_index=sample_index,
        selected_indices=train_idxs,
        window=window,
        split="train",
        num_weeks=config.num_weeks,
        num_days=config.num_days,
        week_unit=config.week_unit,
        day_unit=config.day_unit,
        whiten_prob=config.whiten_prob,
        train_mask_point_ratio=config.train_mask_point_ratio,
        train_mask_short_block_ratio=config.train_mask_short_block_ratio,
        train_mask_long_block_ratio=config.train_mask_long_block_ratio,
        train_mask_short_block_min=config.train_mask_short_block_min,
        train_mask_short_block_max=config.train_mask_short_block_max,
        train_mask_long_block_min=config.train_mask_long_block_min,
        train_mask_long_block_max=config.train_mask_long_block_max,
        input_observed_mask=prepared.training_mask,
        train_visible_mask=train_visible_mask,
        mean=mean,
        std=std,
        seed=config.random_seed,
        train_mask_historical_prob=config.train_mask_historical_prob,
        # Donor patterns come from training windows only; values are never copied.
        historical_donor_starts=sample_index[train_idxs],
        # The process that produced the evaluation mask; never its positions.
        mask_replay_prob=config.train_mask_replay_prob,
        mask_replay_spec=mask_replay_spec,
    )
    if config.max_train_samples and len(train_dataset) > config.max_train_samples:
        # Cap the epoch length; the epoch scheduler walks disjoint blocks so
        # no window is over-represented.
        from lib.grin_datasets import EpochSubsetDataset

        train_dataset = EpochSubsetDataset(train_dataset, config.max_train_samples)

    eval_visible_mask = prepared.training_mask
    val_dataset = GrinWindowDataset(
        prepared,
        sample_index=sample_index,
        selected_indices=val_idxs,
        window=window,
        split="eval",
        num_weeks=config.num_weeks,
        num_days=config.num_days,
        week_unit=config.week_unit,
        day_unit=config.day_unit,
        whiten_prob=config.whiten_prob,
        input_observed_mask=eval_visible_mask,
        mean=mean,
        std=std,
        seed=config.random_seed,
    )
    test_dataset = GrinWindowDataset(
        prepared,
        sample_index=sample_index,
        selected_indices=test_idxs,
        window=window,
        split="eval",
        num_weeks=config.num_weeks,
        num_days=config.num_days,
        week_unit=config.week_unit,
        day_unit=config.day_unit,
        whiten_prob=config.whiten_prob,
        input_observed_mask=eval_visible_mask,
        mean=mean,
        std=std,
        seed=config.random_seed,
    )

    # This Windows/PyTorch runtime crashes on shutdown with pinned DataLoader
    # buffers. Keep the optimization opt-in and record it in the run config.
    persistent_workers = bool(config.persistent_workers and num_workers > 0)
    if persistent_workers:
        train_dataset.enable_shared_epoch()
    loader_kwargs = dict(num_workers=num_workers, pin_memory=config.pin_memory and torch.cuda.is_available(),
                         collate_fn=collate_window_batch, persistent_workers=persistent_workers)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(config.random_seed), **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                            generator=torch.Generator().manual_seed(config.random_seed + 1), **loader_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False,
                             generator=torch.Generator().manual_seed(config.random_seed + 2), **loader_kwargs)
    return prepared, window, (sample_index, train_idxs, val_idxs, test_idxs), (train_loader, val_loader, test_loader), mean, std


def resolve_run_dir(args: argparse.Namespace, config: TrainConfig) -> Path:
    root = Path(args.experiment_root)
    name = args.run_name or f"{config.dataset_name}_{TRAINING_PROTOCOL_VERSION}_seed{config.random_seed}"
    domain = DATASET_PROTOCOLS[config.dataset_name]["domain"]
    run_dir = root / domain / config.dataset_name / name
    if run_dir.exists() and any(run_dir.iterdir()):
        resume = getattr(args, "resume", None)
        if not resume or Path(resume).resolve() != (run_dir / "last_training_state.pt").resolve():
            raise FileExistsError(f"Run directory is not empty: {run_dir}. Choose a new --run-name or resume its full state.")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    args = parse_args()
    if args.resume and (args.checkpoint or args.mode != "train"):
        raise ValueError("--resume requires training mode and cannot be combined with --checkpoint.")
    if args.max_epochs_per_process < 0:
        raise ValueError("max_epochs_per_process must be nonnegative.")
    if args.mode == "train" and args.max_epochs_per_process and (
        not args.save_resume_state or (args.num_workers > 0 and args.persistent_workers)
    ):
        raise ValueError("Segmented training requires saved full state and non-persistent data workers.")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("cpu_threads must be positive.")
        torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")
    if args.mode == "eval" and not args.checkpoint:
        raise ValueError("Evaluation requires --checkpoint.")
    if not 0.0 < args.ema_decay < 1.0:
        raise ValueError("This EMA-only version requires ema_decay in (0, 1).")
    if not args.aggregate_by or args.aggregate_by[0] != "mean":
        raise ValueError("This protocol selects epochs by mean-aggregated validation MAE; put mean first.")
    prepared_dirs = prepare_grin_datasets(DATASET_ROOT, dataset_names=[args.dataset_name], force=args.force_prepare)
    print("Prepared datasets:")
    for dataset_name, dataset_dir in prepared_dirs.items():
        print(f"  {dataset_name}: {dataset_dir}")
    if args.prepare_only or args.mode == "prepare":
        return

    protocol_window = int(load_prepared_dataset(DATASET_ROOT, args.dataset_name).metadata["window"])
    config = build_train_config(args, protocol_window)
    print(
        "Effective graph config: one input-adaptive window graph; "
        f"k_neighbors={config.k_neighbors}, "
        f"static_prior_weight={config.adr_static_graph_weight}"
    )
    seed_everything(config.random_seed)

    prepared, window, split_info, loaders, mean, std = create_loaders(DATASET_ROOT, config, args.num_workers)
    sample_index, train_idxs, val_idxs, test_idxs = split_info
    train_loader, val_loader, test_loader = loaders

    device = torch.device(args.device)
    use_amp, amp_dtype = resolve_amp_runtime(device, config.amp, config.amp_dtype)
    if config.amp and device.type != "cuda":
        print("AMP requested on a non-CUDA device; running without AMP.")
    elif use_amp:
        print(f"Enabled AMP with dtype={config.amp_dtype}.")
    supports = torch.tensor(prepared.adjacency, dtype=torch.float32, device=device)
    model = build_model(prepared.values.shape[1], window, config)
    if config.ablation_variant != "full":
        import ablations
        ablations.apply_variant(model, config.ablation_variant)
        print(f"Applied ablation variant: {config.ablation_variant} "
              f"(params={sum(p.numel() for p in model.parameters())})")
    model = model.to(device)
    model, _compile_enabled = maybe_enable_torch_compile(model, config.torch_compile, config.compile_mode)
    loss_fn = build_loss(config)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and amp_dtype == torch.float16)

    run_dir = resolve_run_dir(args, config)
    epoch_checkpoint_dir = run_dir / "checkpoints"
    epoch_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    epoch_metrics_path = run_dir / "epoch_metrics.jsonl"
    if args.resume:
        verify_resume_source(run_dir, PROJECT_ROOT)
        if json.loads((run_dir / "config.json").read_text()) != asdict(config):
            raise ValueError("Configuration differs from the existing run.")
    else:
        epoch_metrics_path.write_text("", encoding="utf-8")
        save_json(run_dir / "config.json", asdict(config))
        save_model_source_snapshot(run_dir)
    save_json(
        run_dir / "split_summary.json",
        {
            "num_train_samples": int(len(train_idxs)),
            "num_val_samples": int(len(val_idxs)),
            "num_test_samples": int(len(test_idxs)),
            "window": int(window),
            "aggregate_by": config.aggregate_by,
            "dataset_name": config.dataset_name,
            "in_sample": config.in_sample,
            "mean": mean,
            "std": std,
        },
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
                                 foreach=config.adam_foreach)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.scheduler_tmax,
        eta_min=config.scheduler_eta_min,
    )

    best_val = float("inf")
    best_val_epoch = 0
    patience_count = 0
    best_val_checkpoint_path = run_dir / "best_model.pt"
    evaluation_weights = "ema"
    selected_checkpoint = best_val_checkpoint_path

    if args.checkpoint:
        selected_checkpoint = Path(args.checkpoint).resolve()
        state = load_model_checkpoint(model, selected_checkpoint, device)
        best_val_epoch = int(state["epoch"])
        best_val = state.get("best_val_mae")
        best_val = float("inf") if best_val is None else float(best_val)
        evaluation_weights = state.get("evaluation_weights", "raw")
        print(f"Loaded checkpoint: {selected_checkpoint}")
    elif args.mode == "train":
        ema = ModelEMA(model, config.ema_decay)
        first_epoch = 1
        if args.resume:
            training_state = load_training_state(args.resume, model, optimizer, scheduler, scaler, ema, loaders, config)
            first_epoch = int(training_state["epoch"]) + 1
            best_val = float(training_state["best_val"])
            best_val_epoch = int(training_state["best_val_epoch"])
            patience_count = int(training_state["patience_count"])
            reconcile_saved_outputs(run_dir, first_epoch - 1)
            if best_val_epoch:
                shutil.copy2(epoch_checkpoint_dir / f"{best_val_epoch}.pt", best_val_checkpoint_path)
                committed_best = torch.load(best_val_checkpoint_path, map_location="cpu", weights_only=True)
                save_json(run_dir / "best_val_metrics.json", committed_best["val_metrics"])
                del committed_best
            print(f"Resumed complete training state after epoch {first_epoch - 1}.", flush=True)
            with (run_dir / "resume_events.jsonl").open("a", encoding="utf-8") as events:
                events.write(json.dumps({"completed_epoch": first_epoch - 1, "time_unix": time(), "pid": os.getpid()}) + "\n")
            del training_state
        stop_already_reached = config.patience > 0 and patience_count >= config.patience
        for epoch in range(first_epoch, config.epochs + 1) if not stop_already_reached else ():
            start = time()
            train_loader.dataset.set_epoch(epoch)
            train_stats = run_epoch(
                model, train_loader, optimizer, loss_fn, device, supports,
                config.grad_clip_norm, amp_enabled=use_amp, amp_dtype=amp_dtype,
                scaler=scaler, ema=ema,
            )
            scheduler.step()
            # Selection and checkpoint serialization must see identical weights.
            with ema.apply(model):
                val_metrics = evaluate_split(
                    model, val_loader, prepared, sample_index, val_idxs, device,
                    supports, mean, std, config.aggregate_by,
                    amp_enabled=use_amp, amp_dtype=amp_dtype,
                )
                primary_val = val_metrics[config.aggregate_by[0]]["mae"]
                improved = np.isfinite(primary_val) and primary_val < best_val
                if improved:
                    best_val = float(primary_val)
                    best_val_epoch = epoch
                    patience_count = 0
                else:
                    patience_count += 1
                checkpoint_metrics = dict(
                    train_stats=train_stats, val_metrics=val_metrics,
                    best_val_mae=best_val if np.isfinite(best_val) else None,
                    evaluation_weights=evaluation_weights,
                )
                save_checkpoint_file(
                    epoch_checkpoint_dir / f"{epoch}.pt", model, epoch, config,
                    **checkpoint_metrics,
                )
                if improved:
                    save_checkpoint_file(best_val_checkpoint_path, model, epoch, config, **checkpoint_metrics)
                    save_json(run_dir / "best_val_metrics.json", val_metrics)

            elapsed = time() - start
            print(
                f"Epoch {epoch:03d} | train_total={train_stats['total_loss']:.4f} "
                f"| val_mae={primary_val:.4f} | weights={evaluation_weights} | time={elapsed:.2f}s"
            )
            with epoch_metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "epoch": epoch, "train_stats": train_stats,
                    "val_metrics": val_metrics, "evaluation_weights": evaluation_weights,
                    "elapsed_seconds": elapsed,
                }, ensure_ascii=True) + "\n")
            if config.save_resume_state:
                save_training_state(run_dir / "last_training_state.pt", model, optimizer, scheduler,
                                    scaler, ema, loaders, config, epoch, best_val, best_val_epoch, patience_count)
            if config.patience > 0 and patience_count >= config.patience:
                print(f"Early stopping at epoch {epoch} (best validation epoch {best_val_epoch}).")
                break
            if args.max_epochs_per_process and epoch < config.epochs and epoch - first_epoch + 1 >= args.max_epochs_per_process:
                print(f"Training segment committed at epoch {epoch}; continue with --resume.", flush=True)
                return 75

        if not best_val_checkpoint_path.exists():
            raise RuntimeError("No finite validation score; no checkpoint is eligible for final evaluation.")
        state = load_model_checkpoint(model, best_val_checkpoint_path, device)
        print(f"Restored best validation checkpoint from epoch {state['epoch']}.")

    # Recheck the selected validation weights and evaluate the test set once.
    # Test labels never select an epoch. All reported metrics use mean aggregation.
    selected_val_metrics = evaluate_split(
        model, val_loader, prepared, sample_index, val_idxs, device, supports,
        mean, std, config.aggregate_by, amp_enabled=use_amp, amp_dtype=amp_dtype,
    )
    test_metrics = evaluate_split(
        model, test_loader, prepared, sample_index, test_idxs, device, supports,
        mean, std, config.aggregate_by, amp_enabled=use_amp, amp_dtype=amp_dtype,
    )
    print_metrics_block("selected-validation-checkpoint", test_metrics, config.aggregate_by)
    save_json(run_dir / "test_metrics.json", test_metrics)
    save_json(run_dir / "selected_val_metrics.json", selected_val_metrics)
    save_json(run_dir / "model_selection_summary.json", {
        "model_version": MODEL_VERSION,
        "training_protocol_version": TRAINING_PROTOCOL_VERSION,
        "selection_metric": "validation mean-aggregated MAE",
        "best_val_epoch": best_val_epoch,
        "best_val_mae": None if not np.isfinite(best_val) else best_val,
        "selected_checkpoint": str(selected_checkpoint),
        "evaluation_weights": evaluation_weights,
        "test_evaluated_during_training": False,
        "epoch_checkpoint_dir": str(epoch_checkpoint_dir),
        "mode": "external_checkpoint_evaluation" if args.checkpoint else "train",
    })


if __name__ == "__main__":
    raise SystemExit(main())
