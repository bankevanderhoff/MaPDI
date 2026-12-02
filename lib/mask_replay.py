# -*- coding: utf-8 -*-
"""Replay the test-time evaluation-mask process during training.

`grin_datasets.sample_mask` builds every evaluation mask once per dataset with
a fixed seed. Training never sees that process: it hides a fixed
``whiten_prob`` fraction of the visible entries as points. The density and the
*shape* of the two differ:

* Point settings: training hides 5% of visible entries, the evaluation mask
  hides 25% (traffic, chlorophyll). The evaluation mask is also subtracted from
  the input, so the training input is not sparse -- what differs is the number
  of simultaneously hidden targets.
* Block settings: evaluation draws per-node fault segments with
  ``min_seq..max_seq`` and adds 5% noise; training draws at most 30 steps.

This module rebuilds the same sampler from the dataset metadata so a training
window can be masked by the *process* that produced the evaluation mask
(SDI/PriSTI call this "historical masking"; here it is conditional on the
dataset's own protocol). Only the process is reused -- the evaluation mask
positions themselves are never read during training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The traffic preparation hard-codes 12 and ``12 * 4`` for block segments and
# does not store them in metadata. Chlorophyll stores both in ``mask_params``.
_DOMAIN_BLOCK_DEFAULTS = {
    "traffic": (12, 48),
    "chlorophyll": (7, 30),
    "air_quality": (1, 1),
}


@dataclass(frozen=True)
class MaskReplaySpec:
    """Parameters of the dataset's evaluation-mask generator."""

    mask_kind: str
    p_fault: float
    p_noise: float
    min_seq: int
    max_seq: int

    @classmethod
    def from_metadata(cls, metadata: dict) -> "MaskReplaySpec":
        params = dict(metadata.get("mask_params") or {})
        domain = str(metadata.get("domain", ""))
        default_min, default_max = _DOMAIN_BLOCK_DEFAULTS.get(domain, (1, 1))
        return cls(
            mask_kind=str(metadata.get("mask_kind", "point")),
            p_fault=float(params.get("p_fault", 0.0)),
            p_noise=float(params.get("p_noise", 0.0)),
            min_seq=max(int(params.get("min_seq", default_min)), 1),
            max_seq=max(int(params.get("max_seq", default_max)), 1),
        )

    def describe(self) -> dict:
        return {
            "mask_kind": self.mask_kind,
            "p_fault": self.p_fault,
            "p_noise": self.p_noise,
            "min_seq": self.min_seq,
            "max_seq": self.max_seq,
        }


class MaskReplaySampler:
    """Draw masks with the evaluation-mask process on an arbitrary window."""

    def __init__(self, spec: MaskReplaySpec, seed: int) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(int(seed))

    def sample(self, shape: tuple[int, int], visible: np.ndarray) -> np.ndarray | None:
        """Return a uint8 target mask over ``visible`` entries, or None if empty.

        ``visible`` is the (time, node) array of entries that still have an
        observable value. Entries that are already missing stay missing and are
        never returned as targets.
        """
        visible = np.asarray(visible, dtype=bool)
        if visible.shape != tuple(shape):
            raise ValueError(f"visible has shape {visible.shape}, expected {shape}")
        mask = self._raw_mask(tuple(shape))
        selected = (mask > 0) & visible
        if not selected.any():
            return None
        return selected.astype(np.uint8)

    def _raw_mask(self, shape: tuple[int, int]) -> np.ndarray:
        spec = self.spec
        mask = self.rng.random(shape) < spec.p_fault
        if mask.any() and spec.max_seq >= spec.min_seq:
            span = max(spec.max_seq - spec.min_seq, 0)
            for node in range(shape[1]):
                starts = np.flatnonzero(mask[:, node])
                if not starts.size:
                    continue
                length = spec.min_seq + (int(self.rng.integers(span + 1)) if span else 0)
                extended = np.concatenate([np.arange(s, s + length) for s in starts])
                extended = np.clip(np.unique(extended), 0, shape[0] - 1)
                mask[extended, node] = True
        if spec.p_noise > 0:
            mask = mask | (self.rng.random(shape) < spec.p_noise)
        return mask.astype(np.uint8)
