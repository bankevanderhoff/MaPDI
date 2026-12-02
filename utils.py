# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Sequence

import torch
from torch.nn import Conv2d


def resolve_temporal_slices(length: int, group_lengths: Sequence[int] | None) -> list[tuple[int, int]]:
    if length <= 0:
        return [(0, 0)]
    if not group_lengths:
        return [(0, length)]

    normalized = [int(group_length) for group_length in group_lengths if int(group_length) > 0]
    if not normalized or sum(normalized) != int(length):
        return [(0, length)]

    spans = []
    start = 0
    for group_length in normalized:
        end = start + group_length
        spans.append((start, end))
        start = end
    return spans


class GroupwiseTemporalConv2d(Conv2d):
    """Apply one temporal convolution independently inside each history group."""

    def __init__(self, *args, group_lengths: Sequence[int] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.group_lengths = tuple(
            int(group_length) for group_length in (group_lengths or []) if int(group_length) > 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temporal_slices = resolve_temporal_slices(x.shape[-1], self.group_lengths)
        if len(temporal_slices) == 1:
            return super().forward(x)

        outputs = []
        for start, end in temporal_slices:
            outputs.append(super().forward(x[..., start:end]))
        return torch.cat(outputs, dim=-1)
