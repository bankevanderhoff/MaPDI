from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import requests
import torch
from sklearn.metrics.pairwise import haversine_distances
from torch.utils.data import Dataset

from lib.mask_replay import MaskReplaySampler, MaskReplaySpec


AIR_TEST_MONTHS = (3, 6, 9, 12)
AIR_INFER_FROM = "next"
AIR_ADJ_THRESHOLD = 0.1
TRAFFIC_ADJ_THRESHOLD = 0.1
CHLOROPHYLL_ADJ_THRESHOLD = 0.1
TRAFFIC_FREQ = "5min"
CHLOROPHYLL_FREQ = "D"
CHLOROPHYLL_SYNTHETIC_START = "2000-01-01"
TRAFFIC_MASK_DEFAULTS = {
    "block": {"p_fault": 0.0015, "p_noise": 0.05},
    "point": {"p_fault": 0.0, "p_noise": 0.25},
}
CHLOROPHYLL_MASK_DEFAULTS = {
    "block": {"p_fault": 0.0025, "p_noise": 0.05, "min_seq": 7, "max_seq": 30},
    "point": {"p_fault": 0.0, "p_noise": 0.25, "min_seq": 1, "max_seq": 1},
}
CHLOROPHYLL_WINDOW = 30
CHLOROPHYLL_MONTH_UNIT = 30
CHLOROPHYLL_YEAR_UNIT = 365
AIR_PROTOCOLS = {
    "air36": {
        "domain": "air_quality",
        "window": 36,
        "raw_file": "small36.h5",
        "eval_key": "eval_mask",
        "small": True,
        "default_day_unit": 36,
        "default_week_unit": 36 * 7,
    },
    "air": {
        "domain": "air_quality",
        "window": 24,
        "raw_file": "full437.h5",
        "eval_key": None,
        "small": False,
        "default_day_unit": 24,
        "default_week_unit": 24 * 7,
    },
}
TRAFFIC_PROTOCOLS = {
    "la_block": {
        "domain": "traffic",
        "source_name": "metr_la",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "block",
        "seed": 9101112,
    },
    "la_point": {
        "domain": "traffic",
        "source_name": "metr_la",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 9101112,
    },
    "la_point_eff10": {
        "domain": "traffic",
        "source_name": "metr_la",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 9101010,
        "effective_missing_rate": 0.10,
    },
    "la_point_eff50": {
        "domain": "traffic",
        "source_name": "metr_la",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 9101050,
        "effective_missing_rate": 0.50,
    },
    "la_point_eff70": {
        "domain": "traffic",
        "source_name": "metr_la",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 9101070,
        "effective_missing_rate": 0.70,
    },
    "la_point_eff90": {
        "domain": "traffic",
        "source_name": "metr_la",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 9101090,
        "effective_missing_rate": 0.90,
    },
    "bay_block": {
        "domain": "traffic",
        "source_name": "pems_bay",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "block",
        "seed": 56789,
    },
    "bay_point": {
        "domain": "traffic",
        "source_name": "pems_bay",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 56789,
    },
    "bay_point_eff10": {
        "domain": "traffic",
        "source_name": "pems_bay",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 5678910,
        "effective_missing_rate": 0.10,
    },
    "bay_point_eff50": {
        "domain": "traffic",
        "source_name": "pems_bay",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 5678950,
        "effective_missing_rate": 0.50,
    },
    "bay_point_eff70": {
        "domain": "traffic",
        "source_name": "pems_bay",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 5678970,
        "effective_missing_rate": 0.70,
    },
    "bay_point_eff90": {
        "domain": "traffic",
        "source_name": "pems_bay",
        "window": 24,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 5678990,
        "effective_missing_rate": 0.90,
    },
}
CHLOROPHYLL_PROTOCOLS = {
    "bohai_block": {
        "domain": "chlorophyll",
        "source_name": "bohai",
        "window": CHLOROPHYLL_WINDOW,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "block",
        "seed": 20250423,
        "default_day_unit": CHLOROPHYLL_MONTH_UNIT,
        "default_week_unit": CHLOROPHYLL_YEAR_UNIT,
    },
    "bohai_point": {
        "domain": "chlorophyll",
        "source_name": "bohai",
        "window": CHLOROPHYLL_WINDOW,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 20250423,
        "default_day_unit": CHLOROPHYLL_MONTH_UNIT,
        "default_week_unit": CHLOROPHYLL_YEAR_UNIT,
    },
    "nanhai_block": {
        "domain": "chlorophyll",
        "source_name": "nanhai",
        "window": CHLOROPHYLL_WINDOW,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "block",
        "seed": 20250429,
        "default_day_unit": CHLOROPHYLL_MONTH_UNIT,
        "default_week_unit": CHLOROPHYLL_YEAR_UNIT,
    },
    "nanhai_point": {
        "domain": "chlorophyll",
        "source_name": "nanhai",
        "window": CHLOROPHYLL_WINDOW,
        "split_mode": "sequential",
        "test_len": 0.2,
        "mask_kind": "point",
        "seed": 20250429,
        "default_day_unit": CHLOROPHYLL_MONTH_UNIT,
        "default_week_unit": CHLOROPHYLL_YEAR_UNIT,
    },
}
DATASET_PROTOCOLS = {**AIR_PROTOCOLS, **TRAFFIC_PROTOCOLS, **CHLOROPHYLL_PROTOCOLS}
TRAFFIC_SOURCES = {
    "metr_la": {
        "url": "https://drive.switch.ch/index.php/s/Z8cKHAVyiDqkzaG/download",
        "archive_name": "metr_la.zip",
        "required_files": ("metr_la.h5", "distances_la.csv", "sensor_locations_la.csv", "sensor_ids_la.txt"),
        "data_file": "metr_la.h5",
        "distance_file": "distances_la.csv",
        "locations_file": "sensor_locations_la.csv",
        "node_ids_file": "sensor_ids_la.txt",
        "mask_mode": "exclude_zeros",
        "source_origin": "https://github.com/liyaguang/DCRNN",
    },
    "pems_bay": {
        "url": "https://drive.switch.ch/index.php/s/5NPcgGFAIJ4oFcT/download",
        "archive_name": "pems_bay.zip",
        "required_files": ("pems_bay.h5", "distances_bay.csv", "sensor_locations_bay.csv"),
        "data_file": "pems_bay.h5",
        "distance_file": "distances_bay.csv",
        "locations_file": "sensor_locations_bay.csv",
        "node_ids_file": None,
        "mask_mode": "nan_only",
        "source_origin": "https://github.com/liyaguang/DCRNN",
    },
}
CHLOROPHYLL_SOURCES = {
    "bohai": {
        "required_files": ("bohai_300.csv",),
        "data_file": "bohai_300.csv",
        "source_origin": "local_chlorophyll_bohai",
        "description": "Bohai chlorophyll-a grid, rows are spatial nodes and numeric columns are daily time indices.",
    },
    "nanhai": {
        "required_files": ("nanhai_265.csv",),
        "data_file": "nanhai_265.csv",
        "source_origin": "local_chlorophyll_nanhai",
        "description": "South China Sea chlorophyll-a grid, rows are spatial nodes and numeric columns are daily time indices.",
    },
}


@dataclass
class PreparedGrinDataset:
    name: str
    domain: str
    values: np.ndarray
    raw_values: np.ndarray
    observed_mask: np.ndarray
    eval_mask: np.ndarray
    training_mask: np.ndarray
    adjacency: np.ndarray
    distances: np.ndarray
    timestamps: pd.DatetimeIndex
    node_ids: list[str]
    metadata: dict


def ensure_list(obj):
    if isinstance(obj, (list, tuple)):
        return list(obj)
    return [obj]


def compute_mean(df: pd.DataFrame) -> pd.DataFrame:
    df_mean = df.copy()
    cond0 = [df_mean.index.year, df_mean.index.isocalendar().week, df_mean.index.hour]
    cond1 = [df_mean.index.year, df_mean.index.month, df_mean.index.hour]
    conditions = [cond0, cond1, cond1[1:], cond1[2:]]
    while df_mean.isna().values.sum() and len(conditions):
        nan_mean = df_mean.groupby(conditions[0]).transform("mean")
        df_mean = df_mean.fillna(nan_mean)
        conditions = conditions[1:]
    if df_mean.isna().values.sum():
        df_mean = df_mean.ffill().bfill()
    return df_mean


def infer_mask(df: pd.DataFrame, infer_from: str = AIR_INFER_FROM) -> pd.DataFrame:
    mask = (~df.isna()).astype("uint8")
    eval_mask = pd.DataFrame(index=mask.index, columns=mask.columns, data=0).astype("uint8")
    if infer_from == "previous":
        offset = -1
    elif infer_from == "next":
        offset = 1
    else:
        raise ValueError("infer_from must be either 'previous' or 'next'")
    months = sorted(set(zip(mask.index.year, mask.index.month)))
    for i in range(len(months)):
        j = (i + offset) % len(months)
        year_i, month_i = months[i]
        year_j, month_j = months[j]
        mask_j = mask[(mask.index.year == year_j) & (mask.index.month == month_j)]
        mask_i = mask_j.shift(1, pd.DateOffset(months=12 * (year_i - year_j) + (month_i - month_j)))
        mask_i = mask_i[~mask_i.index.duplicated(keep="first")]
        mask_i = mask_i[np.in1d(mask_i.index, mask.index)]
        eval_mask.loc[mask_i.index] = ~mask_i.loc[mask_i.index] & mask.loc[mask_i.index]
    return eval_mask


def infer_failure_mask_from_month_offsets(df: pd.DataFrame, offsets: Sequence[int]) -> pd.DataFrame:
    observed = (~df.isna()).astype("uint8")
    eval_mask = pd.DataFrame(index=observed.index, columns=observed.columns, data=0).astype("uint8")
    months = sorted(set(zip(observed.index.year, observed.index.month)))
    for offset in offsets:
        for i in range(len(months)):
            j = (i + int(offset)) % len(months)
            year_i, month_i = months[i]
            year_j, month_j = months[j]
            mask_j = observed[(observed.index.year == year_j) & (observed.index.month == month_j)]
            mask_i = mask_j.shift(1, pd.DateOffset(months=12 * (year_i - year_j) + (month_i - month_j)))
            mask_i = mask_i[~mask_i.index.duplicated(keep="first")]
            mask_i = mask_i[np.in1d(mask_i.index, observed.index)]
            inferred = (~mask_i.loc[mask_i.index].astype(bool) & observed.loc[mask_i.index].astype(bool)).astype("uint8")
            eval_mask.loc[mask_i.index] = np.maximum(eval_mask.loc[mask_i.index].values, inferred.values)
    return eval_mask


def sample_mask(shape, p=0.002, p_noise=0.0, max_seq=1, min_seq=1, rng=None) -> np.ndarray:
    if rng is None:
        rand = np.random.random
        randint = np.random.randint
    else:
        rand = rng.random
        randint = rng.integers
    mask = rand(shape) < p
    for col in range(mask.shape[1]):
        idxs = np.flatnonzero(mask[:, col])
        if not len(idxs):
            continue
        fault_len = min_seq
        if max_seq > min_seq:
            fault_len = fault_len + int(randint(max_seq - min_seq))
        idxs_ext = np.concatenate([np.arange(i, i + fault_len) for i in idxs])
        idxs = np.unique(idxs_ext)
        idxs = np.clip(idxs, 0, shape[0] - 1)
        mask[idxs, col] = True
    mask = mask | (rand(mask.shape) < p_noise)
    return mask.astype("uint8")


def sample_observed_mask_to_effective_rate(
    observed_mask: np.ndarray,
    target_effective_missing_rate: float,
    rng=None,
    base_eval_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Sample observed entries so raw missing plus artificial missing hits a target rate."""
    rng = np.random.default_rng() if rng is None else rng
    observed = np.asarray(observed_mask, dtype=np.uint8) > 0
    if base_eval_mask is not None:
        eval_mask = (np.asarray(base_eval_mask, dtype=np.uint8) > 0) & observed
    else:
        eval_mask = np.zeros_like(observed, dtype=bool)

    total = int(observed.size)
    target_missing = int(round(float(target_effective_missing_rate) * total))
    raw_missing = int((~observed).sum())
    required_eval = max(target_missing - raw_missing, 0)
    required_eval = min(required_eval, int(observed.sum()))
    current_eval = int(eval_mask.sum())
    if current_eval >= required_eval:
        if current_eval > required_eval:
            keep = rng.choice(np.flatnonzero(eval_mask.ravel()), size=required_eval, replace=False)
            next_eval = np.zeros(eval_mask.size, dtype=bool)
            next_eval[keep] = True
            eval_mask = next_eval.reshape(eval_mask.shape)
        return eval_mask.astype(np.uint8)

    candidates = np.flatnonzero((observed & ~eval_mask).ravel())
    add = rng.choice(candidates, size=required_eval - current_eval, replace=False)
    flat = eval_mask.ravel().copy()
    flat[add] = True
    return flat.reshape(eval_mask.shape).astype(np.uint8)


def sample_candidate_mask_to_effective_rate(
    observed_mask: np.ndarray,
    target_effective_missing_rate: float,
    candidate_eval_mask: np.ndarray,
    rng=None,
    protected_eval_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Downsample/supplement a candidate failure mask while preserving required base targets."""
    rng = np.random.default_rng() if rng is None else rng
    observed = np.asarray(observed_mask, dtype=np.uint8) > 0
    candidate = (np.asarray(candidate_eval_mask, dtype=np.uint8) > 0) & observed
    protected = np.zeros_like(observed, dtype=bool)
    if protected_eval_mask is not None:
        protected = (np.asarray(protected_eval_mask, dtype=np.uint8) > 0) & observed
        candidate = candidate | protected

    total = int(observed.size)
    target_missing = int(round(float(target_effective_missing_rate) * total))
    raw_missing = int((~observed).sum())
    required_eval = max(target_missing - raw_missing, 0)
    required_eval = min(required_eval, int(observed.sum()))

    if int(protected.sum()) >= required_eval:
        keep = rng.choice(np.flatnonzero(protected.ravel()), size=required_eval, replace=False)
        out = np.zeros(protected.size, dtype=bool)
        out[keep] = True
        return out.reshape(protected.shape).astype(np.uint8)

    out = protected.copy()
    needed = required_eval - int(out.sum())
    pool = np.flatnonzero((candidate & ~out).ravel())
    if len(pool) < needed:
        pool = np.flatnonzero((observed & ~out).ravel())
    add = rng.choice(pool, size=needed, replace=False)
    flat = out.ravel()
    flat[add] = True
    return flat.reshape(out.shape).astype(np.uint8)


def geographical_distance(latlon: pd.DataFrame, to_rad: bool = True) -> pd.DataFrame:
    avg_earth_radius_km = 6371.0088
    latlon_pairs = latlon.values
    if to_rad:
        latlon_pairs = np.vectorize(np.radians)(latlon_pairs)
    distances = haversine_distances(latlon_pairs) * avg_earth_radius_km
    return pd.DataFrame(distances, index=latlon.index, columns=latlon.index)


def thresholded_gaussian_kernel(x: np.ndarray, theta: float | None = None, threshold: float | None = None) -> np.ndarray:
    if theta is None:
        theta = float(np.std(x))
    weights = np.exp(-np.square(x / theta))
    if threshold is not None:
        weights[weights < threshold] = 0.0
    return weights


def masked_mae(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    valid = mask > 0
    if not np.any(valid):
        return float("nan")
    err = np.abs(y_hat[valid] - y[valid])
    return float(err.mean())


def masked_mse(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    valid = mask > 0
    if not np.any(valid):
        return float("nan")
    err = np.square(y_hat[valid] - y[valid])
    return float(err.mean())


def masked_mre(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    valid = mask > 0
    if not np.any(valid):
        return float("nan")
    err = np.abs(y_hat[valid] - y[valid]).sum()
    denom = np.abs(y[valid]).sum() + 1.0e-8
    return float(err / denom)


def masked_mape(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    valid = mask > 0
    if not np.any(valid):
        return float("nan")
    err = np.abs((y_hat[valid] - y[valid]) / (y[valid] + 1.0e-8))
    return float(err.mean())


def _masked_vectors(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = (mask > 0) & np.isfinite(y_hat) & np.isfinite(y)
    if not np.any(valid):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    return y_hat[valid].astype(np.float64, copy=False), y[valid].astype(np.float64, copy=False)


def masked_pcc(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    pred, target = _masked_vectors(y_hat, y, mask)
    if pred.size < 2:
        return float("nan")
    pred_centered = pred - pred.mean()
    target_centered = target - target.mean()
    denom = math.sqrt(float(np.square(pred_centered).sum() * np.square(target_centered).sum()))
    if not math.isfinite(denom) or denom <= 1.0e-12:
        return float("nan")
    return float(np.dot(pred_centered, target_centered) / denom)


def masked_ssim(y_hat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    pred, target = _masked_vectors(y_hat, y, mask)
    if pred.size == 0:
        return float("nan")

    mu_pred = float(pred.mean())
    mu_target = float(target.mean())
    var_pred = float(np.mean(np.square(pred - mu_pred)))
    var_target = float(np.mean(np.square(target - mu_target)))
    cov = float(np.mean((pred - mu_pred) * (target - mu_target)))

    value_min = float(min(pred.min(), target.min()))
    value_max = float(max(pred.max(), target.max()))
    dynamic_range = value_max - value_min
    if not math.isfinite(dynamic_range) or dynamic_range <= 1.0e-8:
        dynamic_range = 1.0

    c1 = (0.01 * dynamic_range) ** 2
    c2 = (0.03 * dynamic_range) ** 2
    numerator = (2.0 * mu_pred * mu_target + c1) * (2.0 * cov + c2)
    denominator = (mu_pred * mu_pred + mu_target * mu_target + c1) * (var_pred + var_target + c2)
    if not math.isfinite(denominator) or abs(denominator) <= 1.0e-12:
        return float("nan")
    return float(numerator / denominator)


def prediction_dataframe(
    predictions: np.ndarray,
    timestamp_windows: Sequence[pd.DatetimeIndex],
    columns: Sequence[str],
    aggregate_by: str | Sequence[str] = "mean",
):
    frames = [pd.DataFrame(data=pred, index=idx, columns=columns) for pred, idx in zip(predictions, timestamp_windows)]
    df = pd.concat(frames)
    grouped = df.groupby(df.index)
    methods = ensure_list(aggregate_by)
    results = []
    for method in methods:
        if method == "mean":
            results.append(grouped.mean())
        elif method == "central":
            results.append(grouped.aggregate(lambda x: x.iloc[len(x) // 2]))
        elif method == "last":
            results.append(grouped.aggregate(lambda x: x.iloc[0]))
        else:
            raise ValueError(f"Unsupported aggregate_by: {method!r}")
    if isinstance(aggregate_by, str):
        return results[0]
    return results


def sample_starts(length: int, window: int, stride: int = 1) -> np.ndarray:
    return np.arange(max(length - window + 1, 0), dtype=np.int64)[::stride]


def disjoint_months(
    sample_index: np.ndarray,
    timestamps: pd.DatetimeIndex,
    window: int,
    months: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    idxs = np.arange(len(sample_index), dtype=np.int64)
    months = np.array(list(months), dtype=np.int64)
    start_in_months = np.in1d(timestamps[sample_index].month, months)
    end_in_months = np.in1d(timestamps[sample_index + window - 1].month, months)
    idxs_in_months = start_in_months & end_in_months
    after_idxs = idxs[idxs_in_months]

    prev_months = np.setdiff1d(np.arange(1, 13), months)
    start_in_prev = np.in1d(timestamps[sample_index].month, prev_months)
    end_in_prev = np.in1d(timestamps[sample_index + window - 1].month, prev_months)
    prev_idxs = idxs[start_in_prev & end_in_prev]
    return prev_idxs, after_idxs


def expand_time_indices(sample_index: np.ndarray, selected_indices: np.ndarray, window: int) -> np.ndarray:
    if len(selected_indices) == 0:
        return np.array([], dtype=np.int64)
    expanded = [np.arange(sample_index[idx], sample_index[idx] + window, dtype=np.int64) for idx in selected_indices]
    return np.unique(np.concatenate(expanded))


def build_air_splits(
    timestamps: pd.DatetimeIndex,
    window: int,
    val_len: float,
    in_sample: bool,
    stride: int = 1,
    test_months: Sequence[int] = AIR_TEST_MONTHS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts = sample_starts(len(timestamps), window, stride=stride)
    nontest_idxs, test_idxs = disjoint_months(starts, timestamps, window, test_months)

    if in_sample:
        train_idxs = np.arange(len(starts), dtype=np.int64)
        val_months = [month - 1 for month in test_months]
        _, val_idxs = disjoint_months(starts, timestamps, window, val_months)
        return starts, train_idxs, val_idxs, test_idxs

    resolved_val_len = int(val_len * len(nontest_idxs)) if val_len < 1 else int(val_len)
    resolved_val_len = max(resolved_val_len // len(test_months), 1)

    if len(test_idxs) <= 1:
        val_idxs = nontest_idxs[-resolved_val_len:]
    else:
        delta = np.diff(test_idxs)
        boundary = test_idxs[1:][delta > delta.min()]
        if len(boundary) < len(test_months):
            boundary = np.insert(boundary, 0, test_idxs[0])
        month_val_idxs = [np.arange(v_idx - resolved_val_len, v_idx, dtype=np.int64) - window for v_idx in boundary]
        val_idxs = np.concatenate(month_val_idxs) % len(starts)

    val_coverage = np.zeros(len(timestamps), dtype=bool)
    for idx in val_idxs:
        start = starts[idx]
        val_coverage[start:start + window] = True

    train_mask = np.ones(len(nontest_idxs), dtype=bool)
    for pos, idx in enumerate(nontest_idxs):
        start = starts[idx]
        if val_coverage[start:start + window].any():
            train_mask[pos] = False
    train_idxs = nontest_idxs[train_mask]
    return starts, train_idxs, val_idxs, test_idxs


def build_sequential_splits(
    length: int,
    window: int,
    val_len: float,
    test_len: float,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts = sample_starts(length, window, stride=stride)
    raw_idx = np.arange(length, dtype=np.int64)
    resolved_test_len = int(test_len * len(raw_idx)) if test_len < 1 else int(test_len)
    resolved_val_len = int(val_len * (len(raw_idx) - resolved_test_len)) if val_len < 1 else int(val_len)
    resolved_test_len = max(resolved_test_len, window)
    resolved_val_len = max(resolved_val_len, window)

    test_start = len(raw_idx) - resolved_test_len
    val_start = test_start - resolved_val_len

    train_idxs = np.where(starts < max(val_start - window, 0))[0].astype(np.int64)
    val_idxs = np.where((starts >= val_start) & (starts < max(test_start - window, val_start)))[0].astype(np.int64)
    test_idxs = np.where(starts >= test_start)[0].astype(np.int64)
    return starts, train_idxs, val_idxs, test_idxs


def _processed_dir(dataset_root: Path, domain: str, dataset_name: str) -> Path:
    return dataset_root / domain / "processed" / dataset_name


def _stream_download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60, stream=True)
    response.raise_for_status()
    with destination.open("wb") as fh:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)


def _extract_selected_files(archive_path: Path, destination_dir: Path, required_files: Sequence[str]) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    required = set(required_files)
    with zipfile.ZipFile(archive_path) as archive:
        found = set()
        for member in archive.infolist():
            base = Path(member.filename).name
            if base in required:
                with archive.open(member) as src, (destination_dir / base).open("wb") as dst:
                    dst.write(src.read())
                found.add(base)
        missing = sorted(required - found)
        if missing:
            raise FileNotFoundError(f"Archive {archive_path} is missing expected files: {missing}")


def _prepare_traffic_raw_sources(dataset_root: Path) -> dict[str, Path]:
    outputs = {}
    raw_root = dataset_root / "traffic" / "raw"
    for source_name, source in TRAFFIC_SOURCES.items():
        source_dir = raw_root / source_name
        required_paths = [source_dir / file_name for file_name in source["required_files"]]
        if all(path.exists() for path in required_paths):
            outputs[source_name] = source_dir
            continue
        archive_path = source_dir / source["archive_name"]
        _stream_download(source["url"], archive_path)
        _extract_selected_files(archive_path, source_dir, source["required_files"])
        outputs[source_name] = source_dir
    return outputs


def _prepare_chlorophyll_raw_sources(dataset_root: Path) -> dict[str, Path]:
    outputs = {}
    raw_root = dataset_root / "chlorophyll" / "raw"
    for source_name, source in CHLOROPHYLL_SOURCES.items():
        source_dir = raw_root / source_name
        required_paths = [source_dir / file_name for file_name in source["required_files"]]
        if all(path.exists() for path in required_paths):
            outputs[source_name] = source_dir
            continue

        legacy_paths = [dataset_root / file_name for file_name in source["required_files"]]
        if all(path.exists() for path in legacy_paths):
            outputs[source_name] = dataset_root
            continue

        expected = required_paths + legacy_paths
        raise FileNotFoundError(
            f"Missing chlorophyll source files for {source_name!r}. Expected one of: "
            + ", ".join(str(path) for path in expected)
        )
    return outputs


def _build_distance_matrix(distances: pd.DataFrame, node_ids: Sequence[str]) -> np.ndarray:
    num_nodes = len(node_ids)
    matrix = np.ones((num_nodes, num_nodes), dtype=np.float32) * np.inf
    node_to_index = {int(node_id): i for i, node_id in enumerate(node_ids)}
    for row in distances.values:
        src = int(row[0])
        dst = int(row[1])
        if src not in node_to_index or dst not in node_to_index:
            continue
        matrix[node_to_index[src], node_to_index[dst]] = float(row[2])
    return matrix


def _build_similarity_from_distances(distances: np.ndarray, threshold: float) -> np.ndarray:
    finite_distances = distances.reshape(-1)
    finite_distances = finite_distances[~np.isinf(finite_distances)]
    sigma = float(finite_distances.std()) if len(finite_distances) else 1.0
    adjacency = thresholded_gaussian_kernel(distances, theta=sigma, threshold=threshold).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def _build_traffic_static_support(distances: np.ndarray) -> np.ndarray:
    """Build the shared undirected static support for every traffic protocol."""
    adjacency = _build_similarity_from_distances(distances, TRAFFIC_ADJ_THRESHOLD)
    # Traffic distance files encode directional travel costs, while the
    # spatial completion prior uses an undirected proximity signal.
    adjacency = (0.5 * (adjacency + adjacency.T)).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def _fill_missing_temporal_values(values: np.ndarray) -> np.ndarray:
    filled = pd.DataFrame(values).interpolate(axis=0, limit_direction="both").ffill().bfill()
    filled_values = filled.to_numpy(dtype=np.float32)
    if not np.isnan(filled_values).any():
        return filled_values

    with np.errstate(invalid="ignore"):
        col_means = np.nanmean(filled_values, axis=0)
        global_mean = float(np.nanmean(filled_values))
    if not math.isfinite(global_mean):
        global_mean = 0.0
    col_means = np.where(np.isfinite(col_means), col_means, global_mean).astype(np.float32)
    rows, cols = np.where(np.isnan(filled_values))
    filled_values[rows, cols] = col_means[cols]
    return filled_values.astype(np.float32)


def _load_chlorophyll_source(raw_path: Path) -> dict:
    raw = pd.read_csv(raw_path)
    required_columns = {"date", "lat", "lon"}
    missing_columns = sorted(required_columns - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Chlorophyll CSV {raw_path} is missing required columns: {missing_columns}")

    time_columns = [col for col in raw.columns if col not in required_columns]
    if not time_columns:
        raise ValueError(f"Chlorophyll CSV {raw_path} has no time columns.")

    time_labels_raw = np.asarray(pd.to_numeric(pd.Index(time_columns), errors="coerce"), dtype=np.float64)
    if np.isnan(time_labels_raw).any():
        bad_columns = [time_columns[i] for i in np.flatnonzero(np.isnan(time_labels_raw))[:10]]
        raise ValueError(f"Chlorophyll time columns must be numeric. Bad columns include: {bad_columns}")
    if not np.allclose(time_labels_raw, np.round(time_labels_raw)):
        raise ValueError(f"Chlorophyll time columns must be integer-like labels: {raw_path}")

    order = np.argsort(time_labels_raw)
    ordered_time_columns = [time_columns[i] for i in order]
    time_labels = np.round(time_labels_raw[order]).astype(np.int64)
    values_by_node = raw.loc[:, ordered_time_columns].apply(pd.to_numeric, errors="coerce")
    raw_values = values_by_node.to_numpy(dtype=np.float32).T
    observed_mask = np.isfinite(raw_values).astype(np.uint8)
    filled_values = _fill_missing_temporal_values(raw_values)

    node_ids = raw["date"].astype(str).tolist()
    lat = pd.to_numeric(raw["lat"], errors="coerce")
    lon = pd.to_numeric(raw["lon"], errors="coerce")
    if lat.isna().any() or lon.isna().any():
        raise ValueError(f"Chlorophyll CSV {raw_path} contains invalid lat/lon values.")

    locations = pd.DataFrame(
        {
            "node_id": node_ids,
            "lat": lat.astype(float),
            "lon": lon.astype(float),
        }
    )
    coords = locations.set_index("node_id").loc[:, ["lat", "lon"]]
    distances = geographical_distance(coords, to_rad=True).values.astype(np.float32)
    adjacency = _build_similarity_from_distances(distances, CHLOROPHYLL_ADJ_THRESHOLD)
    timestamps = pd.date_range(
        CHLOROPHYLL_SYNTHETIC_START,
        periods=filled_values.shape[0],
        freq=CHLOROPHYLL_FREQ,
    )

    full_time_labels = np.arange(int(time_labels.min()), int(time_labels.max()) + 1, dtype=np.int64)
    missing_time_labels = sorted(set(full_time_labels.tolist()) - set(time_labels.tolist()))
    return {
        "values": filled_values,
        "raw_values": raw_values,
        "observed_mask": observed_mask,
        "adjacency": adjacency.astype(np.float32),
        "distances": distances,
        "timestamps": timestamps,
        "node_ids": node_ids,
        "locations": locations,
        "time_labels": time_labels,
        "missing_time_labels": missing_time_labels,
    }


def _prepare_air_quality_dataset(dataset_root: Path, dataset_name: str, protocol: dict, force: bool) -> Path:
    raw_dir = dataset_root / "air_quality" / "raw" / "grin_air_quality_data"
    if not raw_dir.exists():
        raise FileNotFoundError(
            "Expected GRIN air-quality raw files under "
            f"{raw_dir}. Download and extract the official GRIN package first."
        )

    raw_path = raw_dir / protocol["raw_file"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {raw_path}")

    processed_dir = _processed_dir(dataset_root, "air_quality", dataset_name)
    data_path = processed_dir / "data.npz"
    metadata_path = processed_dir / "metadata.json"
    stations_path = processed_dir / "stations.csv"
    if not force and data_path.exists() and metadata_path.exists() and stations_path.exists():
        return processed_dir

    processed_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(pd.read_hdf(raw_path, "pm25"))
    stations = pd.DataFrame(pd.read_hdf(raw_path, "stations"))
    observed_mask = (~np.isnan(df.values)).astype(np.uint8)
    protected_eval_mask = None
    if protocol["eval_key"] is None:
        eval_mask_df = infer_mask(df, infer_from=AIR_INFER_FROM)
    else:
        eval_mask_df = pd.DataFrame(pd.read_hdf(raw_path, protocol["eval_key"]))
        protected_eval_mask = (eval_mask_df.values.astype(np.uint8) & observed_mask).astype(np.uint8)
    if "failure_offsets" in protocol:
        eval_mask_df = infer_failure_mask_from_month_offsets(df, protocol["failure_offsets"])
    eval_mask = (eval_mask_df.values.astype(np.uint8) & observed_mask).astype(np.uint8)
    if "effective_missing_rate" in protocol:
        rng = np.random.default_rng(int(protocol.get("mask_seed", 3210)))
        if "failure_offsets" in protocol:
            eval_mask = sample_candidate_mask_to_effective_rate(
                observed_mask,
                target_effective_missing_rate=float(protocol["effective_missing_rate"]),
                candidate_eval_mask=eval_mask,
                rng=rng,
                protected_eval_mask=protected_eval_mask,
            )
        else:
            eval_mask = sample_observed_mask_to_effective_rate(
                observed_mask,
                target_effective_missing_rate=float(protocol["effective_missing_rate"]),
                rng=rng,
                base_eval_mask=eval_mask,
            )
    filled_df = df.fillna(compute_mean(df))
    coords = stations.loc[:, ["latitude", "longitude"]]
    distances = geographical_distance(coords, to_rad=True).values.astype(np.float32)
    theta = float(np.std(distances[:36, :36]))
    adjacency = thresholded_gaussian_kernel(distances, theta=theta, threshold=AIR_ADJ_THRESHOLD).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)
    training_mask = (observed_mask & (1 - eval_mask)).astype(np.uint8)

    np.savez_compressed(
        data_path,
        values=filled_df.values.astype(np.float32),
        raw_values=df.values.astype(np.float32),
        observed_mask=observed_mask,
        eval_mask=eval_mask,
        training_mask=training_mask,
        adjacency=adjacency,
        distances=distances,
        timestamps=df.index.astype("datetime64[ns]").astype(np.int64),
        node_ids=np.array([str(col) for col in df.columns], dtype="<U32"),
    )
    stations.to_csv(stations_path, encoding="utf-8")

    metadata = {
        "dataset_name": dataset_name,
        "domain": "air_quality",
        "window": int(protocol["window"]),
        "split_mode": "air_months",
        "adj_threshold": AIR_ADJ_THRESHOLD,
        "test_months": list(AIR_TEST_MONTHS),
        "infer_eval_from": AIR_INFER_FROM,
        "raw_file": protocol["raw_file"],
        "num_nodes": int(df.shape[1]),
        "num_steps": int(df.shape[0]),
        "time_start": str(df.index.min()),
        "time_end": str(df.index.max()),
        "day_steps": 24,
        "default_day_unit": int(protocol["default_day_unit"]),
        "default_week_unit": int(protocol["default_week_unit"]),
        "source_package": "https://mega.nz/folder/qwwG3Qba#c6qFTeT7apmZKKyEunCzSg",
        "source_origin": "https://www.microsoft.com/en-us/research/project/urban-computing/?lang=ja",
        "source_origin_alt": "https://www.microsoft.com/en-us/research/redirect/?ref=https%3A%2F%2Fresearch.microsoft.com%2Fen-us%2Fprojects%2Furbanair%2F",
        "grin_readme": "https://github.com/Graph-Machine-Learning-Group/grin",
        "raw_missing_rate": float(1.0 - observed_mask.mean()),
        "eval_rate_all": float(eval_mask.mean()),
        "eval_rate_observed": float(eval_mask.sum() / max(int(observed_mask.sum()), 1)),
        "effective_missing_rate": float(1.0 - training_mask.mean()),
    }
    if "effective_missing_rate" in protocol:
        metadata["target_effective_missing_rate"] = float(protocol["effective_missing_rate"])
        metadata["mask_seed"] = int(protocol.get("mask_seed", 3210))
        metadata["mask_protocol"] = "observed_holdout_to_target_effective_missing_rate"
    if "failure_offsets" in protocol:
        metadata["failure_offsets"] = [int(offset) for offset in protocol["failure_offsets"]]
        metadata["mask_protocol"] = "month-offset simulated failure candidates downsampled to target effective missing rate"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    protocol_path = processed_dir / "protocol.json"
    protocol_payload = {
        "dataset_name": dataset_name,
        "domain": "air_quality",
        "protocol": "grin",
        "split_mode": "air_months",
        "window": int(protocol["window"]),
        "batch_size": 32,
        "epochs": 300,
        "aggregate_by": ["mean"],
        "adj_threshold": AIR_ADJ_THRESHOLD,
        "num_weeks": 1,
        "num_days": 1,
        "recent_window": int(protocol["window"]),
        "default_day_unit": int(protocol["default_day_unit"]),
        "default_week_unit": int(protocol["default_week_unit"]),
        "raw_missing_rate": float(1.0 - observed_mask.mean()),
        "eval_rate_all": float(eval_mask.mean()),
        "eval_rate_observed": float(eval_mask.sum() / max(int(observed_mask.sum()), 1)),
        "effective_missing_rate": float(1.0 - training_mask.mean()),
    }
    if "effective_missing_rate" in protocol:
        protocol_payload["target_effective_missing_rate"] = float(protocol["effective_missing_rate"])
        protocol_payload["mask_seed"] = int(protocol.get("mask_seed", 3210))
        protocol_payload["mask_protocol"] = "observed_holdout_to_target_effective_missing_rate"
    if "failure_offsets" in protocol:
        protocol_payload["failure_offsets"] = [int(offset) for offset in protocol["failure_offsets"]]
        protocol_payload["mask_protocol"] = "month-offset simulated failure candidates downsampled to target effective missing rate"
    protocol_path.write_text(json.dumps(protocol_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    return processed_dir


def _prepare_traffic_dataset(dataset_root: Path, dataset_name: str, protocol: dict, force: bool) -> Path:
    raw_dirs = _prepare_traffic_raw_sources(dataset_root)
    source_name = protocol["source_name"]
    source_dir = raw_dirs[source_name]
    source = TRAFFIC_SOURCES[source_name]

    processed_dir = _processed_dir(dataset_root, "traffic", dataset_name)
    data_path = processed_dir / "data.npz"
    metadata_path = processed_dir / "metadata.json"
    if not force and data_path.exists() and metadata_path.exists():
        return processed_dir

    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_hdf(source_dir / source["data_file"])
    raw_df = raw_df.sort_index()
    date_range = pd.date_range(raw_df.index[0], raw_df.index[-1], freq=TRAFFIC_FREQ)
    df = raw_df.reindex(index=date_range)

    if source["mask_mode"] == "exclude_zeros":
        observed_mask = ((~np.isnan(df.values)) & (df.values != 0.0)).astype(np.uint8)
        filled_df = df.mask(df.eq(0.0)).ffill().bfill()
    elif source["mask_mode"] == "nan_only":
        observed_mask = (~np.isnan(df.values)).astype(np.uint8)
        filled_df = df.ffill().bfill()
    else:
        raise ValueError(f"Unsupported mask mode: {source['mask_mode']}")

    if source["node_ids_file"] is None:
        node_ids = [str(node_id) for node_id in df.columns.tolist()]
    else:
        node_ids = (source_dir / source["node_ids_file"]).read_text(encoding="utf-8").strip().split(",")

    distance_frame = pd.read_csv(source_dir / source["distance_file"])
    distances = _build_distance_matrix(distance_frame, node_ids)
    adjacency = _build_traffic_static_support(distances)

    mask_defaults = TRAFFIC_MASK_DEFAULTS[protocol["mask_kind"]]
    rng = np.random.default_rng(protocol["seed"])
    if "effective_missing_rate" in protocol and protocol["mask_kind"] == "point":
        eval_mask = sample_observed_mask_to_effective_rate(
            observed_mask,
            target_effective_missing_rate=float(protocol["effective_missing_rate"]),
            rng=rng,
        )
    else:
        eval_mask = sample_mask(
            observed_mask.shape,
            p=mask_defaults["p_fault"],
            p_noise=mask_defaults["p_noise"],
            min_seq=12,
            max_seq=12 * 4,
            rng=rng,
        )
        eval_mask = (eval_mask & observed_mask).astype(np.uint8)
    training_mask = (observed_mask & (1 - eval_mask)).astype(np.uint8)

    locations = pd.read_csv(source_dir / source["locations_file"])
    np.savez_compressed(
        data_path,
        values=filled_df.values.astype(np.float32),
        raw_values=df.values.astype(np.float32),
        observed_mask=observed_mask,
        eval_mask=eval_mask,
        training_mask=training_mask,
        adjacency=adjacency.astype(np.float32),
        distances=distances.astype(np.float32),
        timestamps=df.index.astype("datetime64[ns]").astype(np.int64),
        node_ids=np.array(node_ids, dtype="<U32"),
    )
    locations.to_csv(processed_dir / "locations.csv", index=False, encoding="utf-8")

    metadata = {
        "dataset_name": dataset_name,
        "domain": "traffic",
        "source_name": source_name,
        "window": int(protocol["window"]),
        "split_mode": "sequential",
        "test_len": float(protocol["test_len"]),
        "adj_threshold": TRAFFIC_ADJ_THRESHOLD,
        "mask_kind": protocol["mask_kind"],
        "mask_params": mask_defaults,
        "mask_seed": int(protocol["seed"]),
        "raw_missing_rate": float(1.0 - observed_mask.mean()),
        "eval_rate_all": float(eval_mask.mean()),
        "eval_rate_observed": float(eval_mask.sum() / max(int(observed_mask.sum()), 1)),
        "effective_missing_rate": float(1.0 - training_mask.mean()),
        "num_nodes": int(df.shape[1]),
        "num_steps": int(df.shape[0]),
        "time_start": str(df.index.min()),
        "time_end": str(df.index.max()),
        "day_steps": 12 * 24,
        "default_day_unit": 12 * 24,
        "default_week_unit": 12 * 24 * 7,
        "source_download": source["url"],
        "source_origin": source["source_origin"],
        "grin_readme": "https://github.com/Graph-Machine-Learning-Group/grin",
    }
    if "effective_missing_rate" in protocol:
        metadata["target_effective_missing_rate"] = float(protocol["effective_missing_rate"])
        metadata["mask_protocol"] = "point observed holdout to target effective missing rate"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    protocol_path = processed_dir / "protocol.json"
    protocol_payload = {
        "dataset_name": dataset_name,
        "domain": "traffic",
        "protocol": "grin",
        "split_mode": "sequential",
        "window": int(protocol["window"]),
        "batch_size": 32,
        "epochs": 300,
        "aggregate_by": ["mean"],
        "adj_threshold": TRAFFIC_ADJ_THRESHOLD,
        "num_weeks": 1,
        "num_days": 1,
        "recent_window": int(protocol["window"]),
        "test_len": float(protocol["test_len"]),
        "raw_missing_rate": float(1.0 - observed_mask.mean()),
        "eval_rate_all": float(eval_mask.mean()),
        "eval_rate_observed": float(eval_mask.sum() / max(int(observed_mask.sum()), 1)),
        "effective_missing_rate": float(1.0 - training_mask.mean()),
    }
    if "effective_missing_rate" in protocol:
        protocol_payload["target_effective_missing_rate"] = float(protocol["effective_missing_rate"])
        protocol_payload["mask_protocol"] = "point observed holdout to target effective missing rate"
    protocol_path.write_text(json.dumps(protocol_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    return processed_dir


def _prepare_chlorophyll_dataset(dataset_root: Path, dataset_name: str, protocol: dict, force: bool) -> Path:
    raw_dirs = _prepare_chlorophyll_raw_sources(dataset_root)
    source_name = protocol["source_name"]
    source_dir = raw_dirs[source_name]
    source = CHLOROPHYLL_SOURCES[source_name]

    processed_dir = _processed_dir(dataset_root, "chlorophyll", dataset_name)
    data_path = processed_dir / "data.npz"
    metadata_path = processed_dir / "metadata.json"
    locations_path = processed_dir / "locations.csv"
    if not force and data_path.exists() and metadata_path.exists() and locations_path.exists():
        return processed_dir

    processed_dir.mkdir(parents=True, exist_ok=True)
    loaded = _load_chlorophyll_source(source_dir / source["data_file"])
    observed_mask = loaded["observed_mask"]

    mask_defaults = CHLOROPHYLL_MASK_DEFAULTS[protocol["mask_kind"]]
    rng = np.random.default_rng(protocol["seed"])
    eval_mask = sample_mask(
        observed_mask.shape,
        p=mask_defaults["p_fault"],
        p_noise=mask_defaults["p_noise"],
        min_seq=mask_defaults["min_seq"],
        max_seq=mask_defaults["max_seq"],
        rng=rng,
    )
    eval_mask = (eval_mask & observed_mask).astype(np.uint8)
    training_mask = (observed_mask & (1 - eval_mask)).astype(np.uint8)

    np.savez_compressed(
        data_path,
        values=loaded["values"].astype(np.float32),
        raw_values=loaded["raw_values"].astype(np.float32),
        observed_mask=observed_mask,
        eval_mask=eval_mask,
        training_mask=training_mask,
        adjacency=loaded["adjacency"].astype(np.float32),
        distances=loaded["distances"].astype(np.float32),
        timestamps=loaded["timestamps"].astype("datetime64[ns]").astype(np.int64),
        node_ids=np.array(loaded["node_ids"], dtype="<U32"),
        time_labels=loaded["time_labels"].astype(np.int64),
    )
    loaded["locations"].to_csv(locations_path, index=False, encoding="utf-8")

    num_observed = int(observed_mask.sum())
    metadata = {
        "dataset_name": dataset_name,
        "domain": "chlorophyll",
        "source_name": source_name,
        "window": int(protocol["window"]),
        "split_mode": "sequential",
        "test_len": float(protocol["test_len"]),
        "adj_threshold": CHLOROPHYLL_ADJ_THRESHOLD,
        "mask_kind": protocol["mask_kind"],
        "mask_params": mask_defaults,
        "mask_seed": int(protocol["seed"]),
        "raw_file": source["data_file"],
        "num_nodes": int(loaded["values"].shape[1]),
        "num_steps": int(loaded["values"].shape[0]),
        "time_start": str(loaded["timestamps"].min()),
        "time_end": str(loaded["timestamps"].max()),
        "time_axis": "synthetic_daily_index",
        "time_frequency": CHLOROPHYLL_FREQ,
        "raw_time_label_start": int(loaded["time_labels"].min()),
        "raw_time_label_end": int(loaded["time_labels"].max()),
        "raw_missing_time_labels": [int(label) for label in loaded["missing_time_labels"]],
        "day_steps": 1,
        "default_day_unit": int(protocol["default_day_unit"]),
        "default_week_unit": int(protocol["default_week_unit"]),
        "raw_missing_rate": float(1.0 - observed_mask.mean()),
        "eval_rate_all": float(eval_mask.mean()),
        "eval_rate_observed": float(eval_mask.sum() / max(num_observed, 1)),
        "source_origin": source["source_origin"],
        "source_description": source["description"],
        "grin_style_protocol": "sequential split, synthetic eval mask, training_mask=observed_mask & ~eval_mask",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    protocol_path = processed_dir / "protocol.json"
    protocol_payload = {
        "dataset_name": dataset_name,
        "domain": "chlorophyll",
        "protocol": "grin",
        "split_mode": "sequential",
        "window": int(protocol["window"]),
        "batch_size": 16,
        "epochs": 30,
        "aggregate_by": ["mean"],
        "adj_threshold": CHLOROPHYLL_ADJ_THRESHOLD,
        "mask_kind": protocol["mask_kind"],
        "mask_params": mask_defaults,
        "num_weeks": 1,
        "num_days": 1,
        "recent_window": int(protocol["window"]),
        "test_len": float(protocol["test_len"]),
        "default_day_unit": int(protocol["default_day_unit"]),
        "default_week_unit": int(protocol["default_week_unit"]),
    }
    protocol_path.write_text(json.dumps(protocol_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    return processed_dir


def prepare_grin_datasets(
    dataset_root: Path,
    dataset_names: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Path]:
    targets = list(dataset_names) if dataset_names is not None else sorted(DATASET_PROTOCOLS.keys())
    outputs = {}
    for dataset_name in targets:
        if dataset_name not in DATASET_PROTOCOLS:
            raise KeyError(f"Unsupported dataset name: {dataset_name}")
        protocol = DATASET_PROTOCOLS[dataset_name]
        if protocol["domain"] == "air_quality":
            outputs[dataset_name] = _prepare_air_quality_dataset(dataset_root, dataset_name, protocol, force)
        elif protocol["domain"] == "traffic":
            outputs[dataset_name] = _prepare_traffic_dataset(dataset_root, dataset_name, protocol, force)
        elif protocol["domain"] == "chlorophyll":
            outputs[dataset_name] = _prepare_chlorophyll_dataset(dataset_root, dataset_name, protocol, force)
        else:
            raise ValueError(f"Unsupported dataset domain: {protocol['domain']}")
    return outputs


def load_prepared_dataset(dataset_root: Path, dataset_name: str) -> PreparedGrinDataset:
    protocol = DATASET_PROTOCOLS[dataset_name]
    processed_dir = _processed_dir(dataset_root, protocol["domain"], dataset_name)
    data_path = processed_dir / "data.npz"
    metadata_path = processed_dir / "metadata.json"
    if not data_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset for {dataset_name!r} not found at {processed_dir}. "
            "Run dataset preparation first."
        )
    payload = np.load(data_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    timestamps = pd.to_datetime(payload["timestamps"].astype(np.int64))
    node_ids = [str(node_id) for node_id in payload["node_ids"].tolist()]
    return PreparedGrinDataset(
        name=dataset_name,
        domain=metadata["domain"],
        values=payload["values"].astype(np.float32),
        raw_values=payload["raw_values"].astype(np.float32),
        observed_mask=payload["observed_mask"].astype(np.uint8),
        eval_mask=payload["eval_mask"].astype(np.uint8),
        training_mask=payload["training_mask"].astype(np.uint8),
        adjacency=payload["adjacency"].astype(np.float32),
        distances=payload["distances"].astype(np.float32),
        timestamps=pd.DatetimeIndex(timestamps),
        node_ids=node_ids,
        metadata=metadata,
    )


class GrinWindowDataset(Dataset):
    def __init__(
        self,
        data: PreparedGrinDataset,
        sample_index: np.ndarray,
        selected_indices: np.ndarray,
        window: int,
        split: str,
        num_weeks: int = 1,
        num_days: int = 1,
        week_unit: int = 24 * 7,
        day_unit: int = 24,
        whiten_prob: float = 0.05,
        train_mask_point_ratio: float = 1.0,
        train_mask_short_block_ratio: float = 0.0,
        train_mask_long_block_ratio: float = 0.0,
        train_mask_short_block_min: int = 2,
        train_mask_short_block_max: int = 4,
        train_mask_long_block_min: int = 5,
        train_mask_long_block_max: int | None = None,
        input_observed_mask: np.ndarray | None = None,
        train_visible_mask: np.ndarray | None = None,
        mean: float = 0.0,
        std: float = 1.0,
        seed: int = 3210,
        train_mask_historical_prob: float = 0.0,
        historical_donor_starts: np.ndarray | None = None,
        mask_replay_prob: float = 0.0,
        mask_replay_spec: MaskReplaySpec | None = None,
    ) -> None:
        super().__init__()
        self.data = data
        self.sample_index = np.asarray(sample_index, dtype=np.int64)
        self.selected_indices = np.asarray(selected_indices, dtype=np.int64)
        self.window = int(window)
        self.split = split
        self.num_weeks = int(num_weeks)
        self.num_days = int(num_days)
        self.week_unit = int(week_unit)
        self.day_unit = int(day_unit)
        self.whiten_prob = float(whiten_prob)
        self.train_mask_point_ratio = max(float(train_mask_point_ratio), 0.0)
        self.train_mask_short_block_ratio = max(float(train_mask_short_block_ratio), 0.0)
        self.train_mask_long_block_ratio = max(float(train_mask_long_block_ratio), 0.0)
        self.train_mask_short_block_min = max(int(train_mask_short_block_min), 1)
        self.train_mask_short_block_max = max(int(train_mask_short_block_max), self.train_mask_short_block_min)
        self.train_mask_long_block_min = max(int(train_mask_long_block_min), 1)
        if train_mask_long_block_max is None:
            self.train_mask_long_block_max = self.window
        else:
            self.train_mask_long_block_max = max(int(train_mask_long_block_max), self.train_mask_long_block_min)
        self.input_observed_mask = (
            np.asarray(input_observed_mask, dtype=np.uint8)
            if input_observed_mask is not None
            else data.training_mask
        )
        self.train_visible_mask = (
            np.asarray(train_visible_mask, dtype=np.uint8)
            if train_visible_mask is not None
            else np.ones(len(data.timestamps), dtype=np.uint8)
        )
        self.mean = float(mean)
        self.std = float(std) if float(std) > 0 else 1.0
        self.seed = int(seed)
        self.epoch = 1
        self._shared_epoch = None
        self.random = np.random.default_rng(seed)
        if not 0.0 < self.whiten_prob <= 1.0:
            raise ValueError("whiten_prob must be in (0, 1].")
        # Historical-pattern masking (CSDI/PriSTI "hybrid + historical"): with
        # this probability the training target is the raw missing pattern of
        # another training window, intersected with the visible positions.
        self.train_mask_historical_prob = float(train_mask_historical_prob)
        if not 0.0 <= self.train_mask_historical_prob <= 1.0:
            raise ValueError("train_mask_historical_prob must be in [0, 1].")
        self.historical_donor_starts = (
            np.asarray(historical_donor_starts, dtype=np.int64)
            if historical_donor_starts is not None
            else np.zeros(0, dtype=np.int64)
        )
        if self.train_mask_historical_prob > 0 and len(self.historical_donor_starts) == 0:
            raise ValueError("Historical-pattern masking requires donor window starts.")
        # Replay the dataset's own evaluation-mask process so the training
        # target density and gap shape match test time (see lib/mask_replay.py).
        self.mask_replay_prob = float(mask_replay_prob)
        if not 0.0 <= self.mask_replay_prob <= 1.0:
            raise ValueError("mask_replay_prob must be in [0, 1].")
        self.mask_replay_spec = mask_replay_spec
        if self.mask_replay_prob > 0 and self.mask_replay_spec is None:
            raise ValueError("Mask replay requires the evaluation-mask specification.")
        self._mask_replayer = (
            MaskReplaySampler(self.mask_replay_spec, seed)
            if self.mask_replay_prob > 0
            else None
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self._shared_epoch is not None:
            self._shared_epoch.fill_(self.epoch)

    def enable_shared_epoch(self) -> None:
        # Persistent worker processes observe RNG updates each epoch.
        self._shared_epoch = torch.tensor([self.epoch], dtype=torch.int64).share_memory_()

    def __len__(self) -> int:
        return len(self.selected_indices)

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def _normalize_observed_input(self, values: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
        normalized = self._normalize(values)
        return np.where(missing_mask > 0, 0.0, normalized).astype(np.float32)

    def _empty_window(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros((length, self.data.values.shape[1]), dtype=np.float32)
        missing_mask = np.ones((length, self.data.values.shape[1]), dtype=np.float32)
        return values, missing_mask

    def _extract_window(self, start: int, length: int, apply_train_visibility: bool) -> tuple[np.ndarray, np.ndarray]:
        if length <= 0:
            return self._empty_window(0)
        end = start + length
        if start < 0 or end > len(self.data.timestamps):
            return self._empty_window(length)
        values = self.data.values[start:end]
        observed = self.input_observed_mask[start:end].copy()
        if apply_train_visibility:
            observed = observed * self.train_visible_mask[start:end, None]
        missing_mask = (1 - observed).astype(np.float32)
        return values.astype(np.float32), missing_mask

    def _extract_history(
        self,
        current_start: int,
        count: int,
        unit: int,
        apply_train_visibility: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if count <= 0:
            return self._empty_window(0)
        value_parts = []
        mask_parts = []
        for i in range(count, 0, -1):
            lag_start = current_start - unit * i
            lag_values, lag_mask = self._extract_window(lag_start, self.window, apply_train_visibility)
            value_parts.append(lag_values)
            mask_parts.append(lag_mask)
        return np.concatenate(value_parts, axis=0), np.concatenate(mask_parts, axis=0)

    def _target_budget(self, available: np.ndarray, rate: float | None = None) -> int:
        available_count = int(available.sum())
        if available_count <= 0:
            return 0
        budget = int(round((self.whiten_prob if rate is None else rate) * available_count))
        return min(max(budget, 1), available_count)

    def _sample_point_targets(
        self,
        available: np.ndarray,
        budget: int,
        selected: np.ndarray | None = None,
    ) -> np.ndarray:
        out = np.zeros_like(available, dtype=bool)
        if budget <= 0:
            return out
        blocked = np.zeros_like(available, dtype=bool) if selected is None else selected.astype(bool)
        candidates = np.flatnonzero((available > 0).ravel() & ~blocked.ravel())
        if len(candidates) == 0:
            return out
        count = min(int(budget), len(candidates))
        chosen = self.random.choice(candidates, size=count, replace=False)
        out.ravel()[chosen] = True
        return out

    def _sample_block_targets(
        self,
        available: np.ndarray,
        budget: int,
        min_len: int,
        max_len: int,
        selected: np.ndarray | None = None,
    ) -> np.ndarray:
        out = np.zeros_like(available, dtype=bool)
        if budget <= 0:
            return out
        time_steps, _num_nodes = available.shape
        if time_steps <= 0:
            return out
        min_len = max(min(int(min_len), time_steps), 1)
        max_len = max(min(int(max_len), time_steps), min_len)
        blocked = np.zeros_like(available, dtype=bool) if selected is None else selected.astype(bool)
        candidate_nodes = np.flatnonzero(((available > 0) & ~blocked).sum(axis=0) > 0)
        if len(candidate_nodes) == 0:
            return out

        max_attempts = max(128, int(budget) * 16)
        for _ in range(max_attempts):
            current = int(out.sum())
            if current >= budget:
                break
            node = int(candidate_nodes[self.random.integers(len(candidate_nodes))])
            length = min_len
            if max_len > min_len:
                length = int(self.random.integers(min_len, max_len + 1))
            start = int(self.random.integers(0, time_steps - length + 1))
            segment = (
                (available[start:start + length, node] > 0)
                & ~out[start:start + length, node]
                & ~blocked[start:start + length, node]
            )
            positions = np.flatnonzero(segment)
            if len(positions) == 0:
                continue
            remaining = int(budget - current)
            if len(positions) > remaining:
                positions = positions[:remaining]
            out[start + positions, node] = True
        return out

    def _mixed_mask_counts(self, budget: int) -> tuple[int, int, int]:
        ratios = np.array(
            [
                self.train_mask_point_ratio,
                self.train_mask_short_block_ratio,
                self.train_mask_long_block_ratio,
            ],
            dtype=np.float64,
        )
        ratios = np.maximum(ratios, 0.0)
        if float(ratios.sum()) <= 0.0:
            ratios[0] = 1.0
        raw = ratios / ratios.sum() * int(budget)
        counts = np.floor(raw).astype(np.int64)
        remainder = int(budget - counts.sum())
        if remainder > 0:
            order = np.argsort(-(raw - counts))
            for idx in order[:remainder]:
                counts[idx] += 1
        return int(counts[0]), int(counts[1]), int(counts[2])

    def _sample_historical_targets(self, available: np.ndarray) -> np.ndarray | None:
        """Copy the raw missing pattern of a random training window.

        Only the donor's observation mask is used, never its values. Returns
        None when the copied pattern hides no currently visible position.
        """
        donor = int(self.historical_donor_starts[self.random.integers(len(self.historical_donor_starts))])
        donor_missing = 1 - self.data.observed_mask[donor:donor + self.window]
        selected = (available > 0) & (donor_missing > 0)
        if not selected.any():
            return None
        return selected.astype(np.uint8)

    def _maybe_replay_mask(self, start: int) -> np.ndarray | None:
        """Draw the window's target with the dataset's evaluation-mask process.

        Returns None when replay is disabled or not triggered for this window,
        so callers fall back to the standard self-supervision path.
        """
        if self.mask_replay_prob <= 0 or self._mask_replayer is None:
            return None
        if self.random.random() >= self.mask_replay_prob:
            return None
        # Independent stream per window: the mask depends only on
        # (seed, epoch, sample), never on worker order.
        self._mask_replayer.rng = np.random.default_rng(self.random.integers(0, 2**63 - 1))
        observed = self.data.observed_mask[start:start + self.window]
        return self._mask_replayer.sample(observed.shape, visible=observed > 0)

    def _sample_train_target_mask(self, available: np.ndarray) -> np.ndarray:
        if available.sum() == 0:
            return np.zeros_like(available, dtype=np.uint8)
        # The draw stays behind the guard, so a config with the probability at
        # Zero probability preserves deterministic RNG stream alignment.
        # masks.
        if self.train_mask_historical_prob > 0 and self.random.random() < self.train_mask_historical_prob:
            historical = self._sample_historical_targets(available)
            if historical is not None:
                return historical

        rate = self.whiten_prob
        if self.train_mask_short_block_ratio <= 0.0 and self.train_mask_long_block_ratio <= 0.0:
            # Backward-compatible point-only self-supervision.
            whiten = (self.random.random(available.shape) < rate) & (available > 0)
            if not whiten.any():
                observed_positions = np.argwhere(available > 0)
                chosen = observed_positions[self.random.integers(len(observed_positions))]
                whiten[tuple(chosen)] = True
            return whiten.astype(np.uint8)

        budget = self._target_budget(available, rate)
        point_budget, short_budget, long_budget = self._mixed_mask_counts(budget)
        selected = np.zeros_like(available, dtype=bool)

        if long_budget > 0:
            selected |= self._sample_block_targets(
                available,
                long_budget,
                min_len=self.train_mask_long_block_min,
                max_len=self.train_mask_long_block_max,
            )
        if short_budget > 0:
            selected |= self._sample_block_targets(
                available,
                short_budget,
                min_len=self.train_mask_short_block_min,
                max_len=self.train_mask_short_block_max,
                selected=selected,
            )
        current = int(selected.sum())
        # The remainder already includes the point quota and any unfilled blocks.
        point_budget = max(int(budget - current), 0)
        if point_budget > 0:
            selected |= self._sample_point_targets(available, point_budget, selected=selected)

        if not selected.any():
            observed_positions = np.argwhere(available > 0)
            chosen = observed_positions[self.random.integers(len(observed_positions))]
            selected[tuple(chosen)] = True
        return selected.astype(np.uint8)

    def _hide_targets_in_history(self, mask: np.ndarray, count: int, unit: int, target_mask: np.ndarray) -> None:
        # Small custom lags can overlap the current window. Never expose a
        # self-supervised target through another input branch at the same time.
        for part, lag in enumerate(range(count, 0, -1)):
            relative_times = np.arange(self.window) - lag * unit
            overlap = (relative_times >= 0) & (relative_times < self.window)
            rows = part * self.window + np.flatnonzero(overlap)
            mask[rows] = np.maximum(mask[rows], target_mask[relative_times[overlap]])

    def __getitem__(self, item: int):
        sample_id = int(self.selected_indices[item])
        start = int(self.sample_index[sample_id])
        apply_train_visibility = self.split == "train"
        if apply_train_visibility:
            if self._shared_epoch is not None:
                self.epoch = int(self._shared_epoch[0])
            # Independent of worker count, prefetch order and validation calls.
            self.random = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, sample_id]))

        week_values, week_mask = self._extract_history(start, self.num_weeks, self.week_unit, apply_train_visibility)
        day_values, day_mask = self._extract_history(start, self.num_days, self.day_unit, apply_train_visibility)
        recent_values, recent_missing_mask = self._extract_window(start, self.window, apply_train_visibility)

        if self.split == "train":
            available = (1.0 - recent_missing_mask).astype(np.uint8)
            replay_mask = self._maybe_replay_mask(start)
            if replay_mask is not None:
                # Replay replaces the window's mask instead of adding to it.
                # At test time the input is observed & ~eval_mask and the
                # targets are eval_mask, so the faithful training analogue
                # rebuilds visibility from the raw observed mask and hides
                # exactly the replayed targets.
                target_mask = replay_mask
                observed_raw = self.data.observed_mask[start:start + self.window]
                if apply_train_visibility:
                    observed_raw = observed_raw * self.train_visible_mask[start:start + self.window, None]
                recent_values = self.data.values[start:start + self.window].astype(np.float32)
                recent_missing_mask = (1 - observed_raw).astype(np.float32)
            else:
                target_mask = self._sample_train_target_mask(available)
            recent_input_missing = np.maximum(recent_missing_mask, target_mask.astype(np.float32))
            self._hide_targets_in_history(week_mask, self.num_weeks, self.week_unit, target_mask)
            self._hide_targets_in_history(day_mask, self.num_days, self.day_unit, target_mask)
        else:
            target_mask = self.data.eval_mask[start:start + self.window].astype(np.uint8)
            recent_input_missing = np.maximum(recent_missing_mask, target_mask.astype(np.float32))

        week_input_values = self._normalize_observed_input(week_values, week_mask)
        day_input_values = self._normalize_observed_input(day_values, day_mask)
        recent_input_values = self._normalize_observed_input(recent_values, recent_input_missing)
        target_values = self._normalize(self.data.values[start:start + self.window]).T
        return (
            torch.from_numpy(week_input_values.T[None, ...]),
            torch.from_numpy(week_mask.T[None, ...]),
            torch.from_numpy(day_input_values.T[None, ...]),
            torch.from_numpy(day_mask.T[None, ...]),
            torch.from_numpy(recent_input_values.T[None, ...]),
            torch.from_numpy(recent_input_missing.T[None, ...]),
            torch.from_numpy(target_values),
            torch.from_numpy(target_mask.T.astype(np.float32)),
            torch.tensor(start, dtype=torch.long),
        )


class EpochSubsetDataset(Dataset):
    """Expose a different interleaved slice of a window dataset each epoch.

    Equivalent of an ``itr_per_epoch`` cap: a fixed permutation of the training
    windows is split into ``ceil(n / samples_per_epoch)`` blocks and one block
    is used per epoch, so every window is seen within that many epochs without
    biasing any epoch to a contiguous time range. Only meant for small local
    GPUs; server runs keep ``max_train_samples = 0``.
    """

    def __init__(self, dataset: "GrinWindowDataset", samples_per_epoch: int) -> None:
        self.dataset = dataset
        self.samples_per_epoch = max(int(samples_per_epoch), 1)
        self.full_indices = dataset.selected_indices.copy()
        self.num_window = int(math.ceil(len(dataset) / self.samples_per_epoch))
        self.order = np.random.default_rng(0).permutation(len(dataset)) if len(dataset) >= self.samples_per_epoch else None

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)
        if self.order is None:
            return
        block = (int(epoch) - 1) % self.num_window
        start = block * self.samples_per_epoch
        self.dataset.selected_indices = self.full_indices[self.order[start:start + self.samples_per_epoch]]

    def enable_shared_epoch(self) -> None:
        self.dataset.enable_shared_epoch()

    def __len__(self) -> int:
        return min(len(self.dataset), self.samples_per_epoch)

    def __getitem__(self, item: int):
        return self.dataset[item]


def fit_global_scaler(values: np.ndarray, observed_mask: np.ndarray, time_indices: np.ndarray) -> tuple[float, float]:
    if len(time_indices) == 0:
        return 0.0, 1.0
    train_values = values[time_indices]
    train_observed = observed_mask[time_indices] > 0
    if train_observed.any():
        valid_values = train_values[train_observed]
    else:
        valid_values = train_values.reshape(-1)
    mean = float(valid_values.mean())
    std = float(valid_values.std())
    if not math.isfinite(std) or std <= 0:
        std = 1.0
    return mean, std


def compute_grin_metrics(
    predictions: np.ndarray,
    sample_index: np.ndarray,
    selected_indices: np.ndarray,
    timestamps: pd.DatetimeIndex,
    columns: Sequence[str],
    raw_values: np.ndarray,
    eval_mask: np.ndarray,
    aggregate_by: str | Sequence[str] = "mean",
) -> dict[str, float]:
    timestamp_windows = [
        timestamps[sample_index[idx]:sample_index[idx] + predictions.shape[1]]
        for idx in selected_indices
    ]
    df_hat = prediction_dataframe(predictions, timestamp_windows, columns, aggregate_by=aggregate_by)
    eval_times = expand_time_indices(sample_index, selected_indices, predictions.shape[1])
    true_df = pd.DataFrame(raw_values[eval_times], index=timestamps[eval_times], columns=columns)
    eval_df = pd.DataFrame(eval_mask[eval_times], index=timestamps[eval_times], columns=columns)
    df_hat = df_hat.loc[true_df.index]
    mask = eval_df.values.astype(np.float32)
    y_true = true_df.values.astype(np.float32)
    y_hat = df_hat.values.astype(np.float32)
    return {
        "mae": masked_mae(y_hat, y_true, mask),
        "mse": masked_mse(y_hat, y_true, mask),
        "mape": masked_mape(y_hat, y_true, mask),
        "mre": masked_mre(y_hat, y_true, mask),
        "ssim": masked_ssim(y_hat, y_true, mask),
        "pcc": masked_pcc(y_hat, y_true, mask),
    }
