# -*- coding: utf-8 -*-
"""Mask-aware graph imputation with ADR-inspired dual dynamics.

Learned directed graphs represent predictive dependencies, not identified causal
effects. One input-adaptive graph is shared by the dynamics and decoder.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import GroupwiseTemporalConv2d


MODEL_VERSION = "1.0"

# Legacy unused parameter prefixes stripped on checkpoint load if present.
REMOVED_V4_PREFIXES = (
    "physics_layer.data_reduce.",
    "physics_layer.physics_blocks.0.diffusion_rate",
    "physics_layer.physics_blocks.0.advection_rate",
    "physics_layer.physics_blocks.0.reaction_rate",
    "physics_layer.physics_blocks.0.source_sink_rate",
    "physics_layer.physics_blocks.1.diffusion_rate",
    "physics_layer.physics_blocks.1.advection_rate",
    "physics_layer.physics_blocks.1.reaction_rate",
    "physics_layer.physics_blocks.1.source_sink_rate",
    "physics_layer.physics_blocks.2.diffusion_rate",
    "physics_layer.physics_blocks.2.advection_rate",
    "physics_layer.physics_blocks.2.reaction_rate",
    "physics_layer.physics_blocks.2.source_sink_rate",
)


def strip_removed_parameters(state_dict: dict) -> tuple[dict, list[str]]:
    """Drop legacy unused parameters if present in a state dict."""
    removed = [key for key in state_dict if key.startswith(REMOVED_V4_PREFIXES)]
    return {key: value for key, value in state_dict.items() if key not in removed}, removed


def _observed_only(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    safe_values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.where(mask > 0, torch.zeros_like(safe_values), safe_values)


def _concat_history(
    x_w: torch.Tensor,
    x_w_mask: torch.Tensor,
    x_d: torch.Tensor,
    x_d_mask: torch.Tensor,
    x_r: torch.Tensor,
    x_r_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = torch.cat((x_w, x_d, x_r), dim=-1)
    mask = torch.cat((x_w_mask, x_d_mask, x_r_mask), dim=-1)
    observed = _observed_only(values, mask)
    return values, mask, observed


def _group_slices(group_lengths: Sequence[int], total_length: int) -> list[tuple[int, int]]:
    positive_lengths = [int(length) for length in group_lengths if int(length) > 0]
    if not positive_lengths or sum(positive_lengths) != int(total_length):
        return [(0, int(total_length))]

    spans = []
    start = 0
    for length in positive_lengths:
        end = start + length
        spans.append((start, end))
        start = end
    return spans


def _contiguous_group_lengths(
    group_lengths: Sequence[int],
    group_offsets: Sequence[int] | None,
) -> tuple[int, ...]:
    """Merge input segments that are adjacent in absolute time.

    ``group_offsets`` gives the absolute start of each segment relative to the
    current window. Segments are merged only when the previous one ends exactly
    where the next one starts, so no interpolation crosses a real time gap.
    """
    lengths = [int(length) for length in group_lengths]
    if group_offsets is None or len(group_offsets) != len(lengths):
        return tuple(lengths)
    merged = [lengths[0]]
    previous_end = int(group_offsets[0]) + lengths[0]
    for offset, length in zip(group_offsets[1:], lengths[1:]):
        if int(offset) == previous_end:
            merged[-1] += length
        else:
            merged.append(length)
        previous_end = int(offset) + length
    return tuple(merged)


def _row_normalize_graph(graph: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    graph = graph.clamp_min(0.0)
    return graph / graph.sum(dim=-1, keepdim=True).clamp_min(eps)


def _topk_row_softmax(logits: torch.Tensor, k: int) -> torch.Tensor:
    k = max(min(int(k), int(logits.shape[-1])), 1)
    if k >= logits.shape[-1]:
        return F.softmax(logits, dim=-1)
    top_vals, top_idx = logits.topk(k, dim=-1)
    sparse_logits = logits.new_full(logits.shape, float("-inf"))
    sparse_logits.scatter_(-1, top_idx, top_vals)
    return F.softmax(sparse_logits, dim=-1)


def _softplus_inverse(value: float) -> float:
    value = max(float(value), 1.0e-6)
    return math.log(math.exp(value) - 1.0)


def _logit(value: float) -> float:
    value = min(max(float(value), 1.0e-4), 1.0 - 1.0e-4)
    return math.log(value / (1.0 - value))


class MissingPatternAdaptiveSTCompletionLayer(nn.Module):
    """Build a compact mask-aware completion before graph encoding.

    Candidates without any observational support are excluded from routing;
    the fallback mean is always available, so every softmax row is finite.
    Temporal, interpolation, and gap features use ``candidate_group_lengths``,
    in which input segments that are contiguous in absolute time are merged.
    """

    def __init__(
        self,
        c_in: int,
        hidden_channels: int,
        group_lengths: Sequence[int],
        dropout: float = 0.1,
        candidate_group_lengths: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        original_lengths = tuple(max(int(length), 0) for length in group_lengths)
        positive_lengths = [length for length in original_lengths if length > 0]
        self.base_period = max(int(math.gcd(*positive_lengths)), 1) if positive_lengths else 1
        if candidate_group_lengths is None or sum(int(v) for v in candidate_group_lengths) != sum(original_lengths):
            candidate_group_lengths = original_lengths
        self.group_lengths = tuple(max(int(length), 0) for length in candidate_group_lengths)
        self.total_length = int(sum(self.group_lengths))
        self.candidate_count = 5
        gate_channels = 16 * int(c_in) + 2
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_channels, self.candidate_count * int(c_in), kernel_size=1),
        )

    @staticmethod
    def _fallback_candidate(observed: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        node_count = confidence.sum(dim=-1, keepdim=True)
        node_mean = observed.sum(dim=-1, keepdim=True) / node_count.clamp_min(1.0)
        global_count = confidence.sum(dim=(2, 3), keepdim=True)
        global_mean = observed.sum(dim=(2, 3), keepdim=True) / global_count.clamp_min(1.0)
        fill_value = torch.where(node_count > 0, node_mean, global_mean)
        return torch.where(torch.isfinite(fill_value), fill_value, torch.zeros_like(fill_value)).expand_as(observed)

    def _interpolation_prior(
        self,
        observed: torch.Tensor,
        confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Local linear interpolation prior computed only from visible values."""
        B, C, N, T = observed.shape
        candidate = torch.zeros_like(observed)
        interpolation_confidence = torch.zeros_like(observed)

        for start, end in _group_slices(self.group_lengths, T):
            segment_length = end - start
            if segment_length <= 0:
                continue
            flat_observed = observed[..., start:end].reshape(B * C * N, segment_length)
            flat_valid = (confidence[..., start:end].reshape(B * C * N, segment_length) > 0).to(torch.bool)
            time = torch.arange(segment_length, device=observed.device)

            prev_index = torch.where(flat_valid, time.view(1, -1), time.new_full((1, segment_length), -1))
            prev_index = torch.cummax(prev_index, dim=-1).values
            next_index = torch.where(flat_valid, time.view(1, -1), time.new_full((1, segment_length), segment_length))
            next_index = torch.flip(torch.cummin(torch.flip(next_index, dims=(-1,)), dim=-1).values, dims=(-1,))

            has_prev = prev_index >= 0
            has_next = next_index < segment_length
            safe_prev = prev_index.clamp(0, segment_length - 1)
            safe_next = next_index.clamp(0, segment_length - 1)
            prev_value = flat_observed.gather(1, safe_prev)
            next_value = flat_observed.gather(1, safe_next)

            time_float = time.to(dtype=observed.dtype).view(1, -1)
            prev_distance = (time_float - prev_index.to(dtype=observed.dtype)).clamp_min(0.0)
            next_distance = (next_index.to(dtype=observed.dtype) - time_float).clamp_min(0.0)
            both = has_prev & has_next
            denom = (prev_distance + next_distance).clamp_min(1.0e-6)
            interpolated = (next_distance * prev_value + prev_distance * next_value) / denom

            nearest = torch.where(has_prev, prev_value, torch.where(has_next, next_value, torch.zeros_like(flat_observed)))
            segment_candidate = torch.where(both, interpolated, nearest)
            segment_candidate = torch.where(flat_valid, flat_observed, segment_candidate)

            nearest_distance = torch.where(
                both,
                torch.minimum(prev_distance, next_distance),
                torch.where(has_prev, prev_distance, torch.where(has_next, next_distance, torch.zeros_like(prev_distance))),
            )
            segment_confidence = torch.where(
                both,
                2.0 / (2.0 + prev_distance + next_distance),
                torch.where(has_prev | has_next, 1.0 / (1.0 + nearest_distance), torch.zeros_like(nearest_distance)),
            )
            segment_confidence = torch.where(flat_valid, torch.ones_like(segment_confidence), segment_confidence)
            segment_confidence = torch.where(has_prev | has_next, segment_confidence, torch.zeros_like(segment_confidence))

            candidate[..., start:end] = segment_candidate.view(B, C, N, segment_length)
            interpolation_confidence[..., start:end] = segment_confidence.view(B, C, N, segment_length)

        return candidate, interpolation_confidence.clamp(0.0, 1.0)

    def _local_gap_context(self, mask: torch.Tensor) -> torch.Tensor:
        missing = mask.float().mean(dim=1, keepdim=True)
        contexts = []
        for start, end in _group_slices(self.group_lengths, missing.shape[-1]):
            segment = missing[..., start:end]
            kernel = min(5, end - start)
            if kernel % 2 == 0:
                kernel -= 1
            contexts.append(F.avg_pool2d(segment, kernel_size=(1, kernel), stride=1,
                                        padding=(0, kernel // 2)))
        return torch.cat(contexts, dim=-1)

    @staticmethod
    def _time_index(values: torch.Tensor) -> torch.Tensor:
        time_index = torch.linspace(
            -1.0,
            1.0,
            steps=values.shape[-1],
            device=values.device,
            dtype=values.dtype,
        ).view(1, 1, 1, values.shape[-1])
        return time_index.expand(values.shape[0], 1, values.shape[2], -1)

    @staticmethod
    def _periodic_pair(values: torch.Tensor, period: int) -> tuple[torch.Tensor, torch.Tensor]:
        period = max(min(int(period), int(values.shape[-1])), 1)
        phase = torch.arange(values.shape[-1], device=values.device, dtype=values.dtype)
        phase = (phase % float(period)) / float(period)
        phase = phase.view(1, 1, 1, values.shape[-1])
        angle = 2.0 * torch.pi * phase
        return (
            torch.sin(angle).expand(values.shape[0], 1, values.shape[2], -1),
            torch.cos(angle).expand(values.shape[0], 1, values.shape[2], -1),
        )

    def _cycle_features(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._periodic_pair(values, self.base_period)

    def _phase_candidate(
        self,
        observed: torch.Tensor,
        confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, N, T = observed.shape
        period = max(min(int(self.base_period), T), 1)
        # Aggregate all phase bins in one tensor operation.  This is exactly
        # the per-phase visible-value mean above, but avoids Python loops and
        # scalar ``Tensor.item()`` graph breaks under torch.compile.
        phase_index = torch.arange(T, device=observed.device) % period
        phase_basis = F.one_hot(phase_index, num_classes=period).to(dtype=observed.dtype)
        phase_counts = phase_basis.sum(dim=0).view(1, 1, 1, period)
        denom = torch.einsum("bcnt,tp->bcnp", confidence, phase_basis)
        summed = torch.einsum("bcnt,tp->bcnp", observed, phase_basis)
        phase_values = summed / denom.clamp_min(1.0e-6)
        phase_values = torch.where(denom > 0, phase_values, torch.zeros_like(phase_values))
        candidate = torch.einsum("bcnp,tp->bcnt", phase_values, phase_basis)
        phase_confidence = torch.einsum(
            "bcnp,tp->bcnt",
            (denom / phase_counts.clamp_min(1.0)).clamp(0.0, 1.0),
            phase_basis,
        )
        return candidate, phase_confidence

    def _temporal_candidate(
        self,
        observed: torch.Tensor,
        confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, N, T = observed.shape
        candidate = torch.zeros_like(observed)
        missing_distance = torch.ones_like(observed)
        temporal_confidence = torch.zeros_like(observed)

        for start, end in _group_slices(self.group_lengths, T):
            segment_length = end - start
            flat_observed = observed[..., start:end].reshape(B * C * N, segment_length)
            flat_valid = (confidence[..., start:end].reshape(B * C * N, segment_length) > 0).to(torch.bool)
            time = torch.arange(segment_length, device=observed.device, dtype=observed.dtype)
            distance = (time.view(segment_length, 1) - time.view(1, segment_length)).abs()

            scores = -distance.unsqueeze(0).expand(flat_observed.shape[0], -1, -1)
            scores = scores.masked_fill(~flat_valid.unsqueeze(1), -1.0e4)
            weights = F.softmax(scores, dim=-1)
            segment_candidate = torch.bmm(weights, flat_observed.unsqueeze(-1)).squeeze(-1)

            valid_count = flat_valid.sum(dim=-1, keepdim=True)
            segment_candidate = torch.where(valid_count > 0, segment_candidate, torch.zeros_like(segment_candidate))

            large = distance.new_full((1, segment_length, segment_length), float(max(segment_length, 1)))
            nearest_distance = torch.where(flat_valid.unsqueeze(1), distance.unsqueeze(0), large).min(dim=-1).values
            nearest_distance = torch.where(
                valid_count > 0,
                nearest_distance,
                nearest_distance.new_full(nearest_distance.shape, float(max(segment_length, 1))),
            )
            denom = float(max(segment_length - 1, 1))
            segment_missing_distance = (nearest_distance / denom).clamp(0.0, 1.0)
            segment_temporal_confidence = torch.where(
                valid_count > 0,
                1.0 / (1.0 + nearest_distance),
                torch.zeros_like(nearest_distance),
            )

            candidate[..., start:end] = segment_candidate.view(B, C, N, segment_length)
            missing_distance[..., start:end] = segment_missing_distance.view(B, C, N, segment_length)
            temporal_confidence[..., start:end] = segment_temporal_confidence.view(B, C, N, segment_length)

        return candidate, missing_distance, temporal_confidence

    @staticmethod
    def _support_matrix(
        supports: torch.Tensor | None,
        num_nodes: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if supports is None:
            return torch.eye(num_nodes, device=device, dtype=dtype)
        support = supports.to(device=device, dtype=dtype)
        if support.dim() == 3:
            support = support.mean(dim=0)
        support = support.clamp_min(0.0)
        return support / support.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)

    def _spatial_candidate(
        self,
        observed: torch.Tensor,
        confidence: torch.Tensor,
        supports: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, N, _ = observed.shape
        support = self._support_matrix(supports, N, observed.device, observed.dtype)
        numerator = torch.einsum("nm,bcmt->bcnt", support, observed)
        denominator = torch.einsum("nm,bcmt->bcnt", support, confidence).clamp_min(0.0)
        candidate = numerator / denominator.clamp_min(1.0e-6)
        candidate = torch.where(denominator > 0, candidate, torch.zeros_like(candidate))
        return candidate, denominator.clamp(0.0, 1.0)

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        supports: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        observed = _observed_only(values, mask)
        confidence = (1.0 - mask.float()).clamp(0.0, 1.0)
        interpolation_prior, interpolation_confidence = self._interpolation_prior(observed, confidence)
        fallback = self._fallback_candidate(observed, confidence)
        temporal, missing_distance, temporal_confidence = self._temporal_candidate(observed, confidence)
        spatial, spatial_confidence = self._spatial_candidate(observed, confidence, supports)
        phase, phase_confidence = self._phase_candidate(observed, confidence)
        gap_context = self._local_gap_context(mask)
        time_index = self._time_index(values)
        hour_sin, hour_cos = self._cycle_features(values)

        reliability_summary = confidence.mean(dim=1, keepdim=True)
        gate_input = torch.cat(
            (
                observed,
                mask.float(),
                temporal,
                spatial,
                interpolation_prior,
                fallback,
                phase,
                missing_distance,
                reliability_summary,
                gap_context,
                spatial_confidence.mean(dim=1, keepdim=True),
                time_index,
                hour_sin,
                hour_cos,
                spatial_confidence,
                temporal_confidence,
                interpolation_confidence,
                phase_confidence,
            ),
            dim=1,
        )
        B, C, N, T = values.shape
        prior_confidence = torch.stack(
            (
                temporal_confidence,
                spatial_confidence,
                interpolation_confidence,
                phase_confidence,
                confidence.mean(dim=-1, keepdim=True).expand_as(confidence),
            ),
            dim=2,
        )
        # A candidate with zero support is a placeholder value, not an estimate.
        supported = prior_confidence > 0
        supported[:, :, -1] = True
        gate_logits = self.gate(gate_input).view(B, C, self.candidate_count, N, T)
        gate_logits = gate_logits.masked_fill(~supported, float("-inf"))
        gate_weights = F.softmax(gate_logits, dim=2)
        candidates = torch.stack((temporal, spatial, interpolation_prior, phase, fallback), dim=2)
        imputed = (gate_weights * candidates).sum(dim=2)
        completed = torch.where(mask > 0, imputed, observed)
        completion_confidence = (gate_weights.detach() * prior_confidence).sum(dim=2)
        completion_confidence = torch.where(
            mask > 0,
            completion_confidence,
            torch.ones_like(completion_confidence),
        ).clamp(0.0, 1.0)
        return (
            completed,
            temporal,
            spatial,
            interpolation_prior,
            fallback,
            phase,
            missing_distance,
            gap_context,
            spatial_confidence,
            temporal_confidence,
            phase_confidence,
            hour_sin,
            hour_cos,
            completion_confidence,
        )


class MaskAwareInputEncoder(nn.Module):
    """Encode completed values, missing-pattern features, and reliability."""

    def __init__(
        self,
        c_in: int,
        hidden_channels: int,
        num_nodes: int,
        tem_size: int,
        group_lengths: Sequence[int],
        dropout: float = 0.1,
        candidate_group_lengths: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.tem_size = int(tem_size)
        self.group_lengths = tuple(max(int(length), 0) for length in group_lengths)
        node_embed_channels = min(16, max(4, hidden_channels // 4))
        self.node_embedding = nn.Parameter(torch.randn(num_nodes, node_embed_channels) * 0.02)
        self.completion = MissingPatternAdaptiveSTCompletionLayer(
            c_in=c_in,
            hidden_channels=hidden_channels,
            group_lengths=group_lengths,
            dropout=dropout,
            candidate_group_lengths=candidate_group_lengths,
        )
        feature_channels = 13 * int(c_in) + node_embed_channels + 3
        self.value_proj = nn.Sequential(
            nn.Conv2d(feature_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            GroupwiseTemporalConv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(1, 3),
                padding=(0, 1),
                group_lengths=self.group_lengths,
            ),
        )
        self.gate_proj = nn.Sequential(
            nn.Conv2d(8, hidden_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.GroupNorm(1, hidden_channels)
        time = torch.linspace(-1.0, 1.0, steps=tem_size, dtype=torch.float32).view(1, 1, 1, tem_size)
        self.register_buffer("time_index", time, persistent=False)

    def _time_features(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[-1] == self.tem_size:
            time_index = self.time_index.to(device=values.device, dtype=values.dtype)
        else:
            time_index = torch.linspace(
                -1.0,
                1.0,
                steps=values.shape[-1],
                device=values.device,
                dtype=values.dtype,
            ).view(1, 1, 1, values.shape[-1])
        return time_index.expand(values.shape[0], 1, values.shape[2], -1)

    def _node_features(self, values: torch.Tensor) -> torch.Tensor:
        return self.node_embedding.to(device=values.device, dtype=values.dtype).t().view(
            1, -1, values.shape[2], 1
        ).expand(values.shape[0], -1, -1, values.shape[-1])

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        supports: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        observed = _observed_only(values, mask)
        (
            init,
            temporal,
            spatial,
            interpolation_prior,
            fallback,
            phase,
            missing_distance,
            gap_context,
            spatial_conf,
            temporal_conf,
            phase_conf,
            hour_sin,
            hour_cos,
            completion_confidence,
        ) = self.completion(values, mask, supports)
        reliability = (1.0 - mask.float()).clamp(0.0, 1.0)
        reliability_summary = reliability.mean(dim=1, keepdim=True)
        time_index = self._time_features(values)
        node_features = self._node_features(values)
        encoder_input = torch.cat(
            (
                observed,
                mask.float(),
                init,
                temporal,
                spatial,
                interpolation_prior,
                fallback,
                phase,
                missing_distance,
                reliability_summary,
                gap_context,
                spatial_conf.mean(dim=1, keepdim=True),
                temporal_conf.mean(dim=1, keepdim=True),
                phase_conf.mean(dim=1, keepdim=True),
                hour_sin,
                hour_cos,
                node_features,
            ),
            dim=1,
        )
        gate_input = torch.cat(
            (
                reliability_summary,
                1.0 - gap_context,
                spatial_conf.mean(dim=1, keepdim=True),
                temporal_conf.mean(dim=1, keepdim=True),
                phase_conf.mean(dim=1, keepdim=True),
                time_index,
                hour_sin,
                hour_cos,
            ),
            dim=1,
        )
        encoded = self.value_proj(encoder_input)
        encoded = self.norm(encoded * (0.5 + self.gate_proj(gate_input)))
        return F.gelu(encoded), init, gap_context, completion_confidence.mean(dim=1, keepdim=True)


class CausalGraphConstructor(nn.Module):
    """Build one window graph, with A[i, j] aggregating source j into target i.

    The public class name is retained; this is not a causal discovery model.
    The graph is based on learned trajectory summaries. Temporal attention is
    evaluated inside each continuous history segment, so a boundary between
    two sampled history windows is never treated as an observed transition.
    """

    def __init__(
        self,
        channels: int,
        num_nodes: int,
        k_neighbors: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        causal_temperature: float = 0.7,
        static_graph_weight: float = 0.35,
        group_lengths: Sequence[int] = (),
        edge_beta_init: float = 0.0,
        edge_gamma_init: float = 0.0,
        edge_halfcount: float = 0.05,
    ) -> None:
        super().__init__()
        self.k_neighbors = int(k_neighbors)
        self.causal_temperature = float(causal_temperature)
        self.static_graph_weight = float(static_graph_weight)
        self.group_lengths = tuple(int(length) for length in group_lengths if int(length) > 0)
        # The dimensions are derived from the requested hidden size and do
        # not depend on a dataset's sampling period or node count.
        self.temporal_heads = 2
        self.temporal_dim = max(4, int(hidden_dim) // 2)
        self.segment_dim = self.temporal_heads * self.temporal_dim
        signature_dim = 2 * self.segment_dim + 2
        step_input_dim = int(channels) + 2
        self.step_value = nn.Linear(step_input_dim, self.segment_dim, bias=False)
        self.step_score = nn.Sequential(
            nn.Linear(step_input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.temporal_heads),
        )
        self.segment_score = nn.Sequential(
            nn.Linear(self.segment_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.query = nn.Sequential(
            nn.Linear(signature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )
        self.key = nn.Sequential(
            nn.Linear(signature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )
        node_dim = min(16, max(4, hidden_dim // 4))
        self.node_receiver_embedding = nn.Parameter(torch.randn(num_nodes, node_dim) * 0.02)
        self.node_sender_embedding = nn.Parameter(torch.randn(num_nodes, node_dim) * 0.02)
        # An edge is only as trustworthy as the number of steps on which both of
        # its endpoints are visible. beta starts at 0, so v5.2 without training
        # Zero initialization recovers the unweighted baseline score.
        self.edge_beta = nn.Parameter(torch.tensor(float(edge_beta_init)))
        # Post-softmax shrinkage: A_ij ~ softmax(L)_ij * kappa_ij^gamma, row-
        # normalised. Applied after the softmax because the pre-softmax term
        # only shifts logits, which top-k selection absorbs (measured: 0.98
        # neighbour overlap and zero MAE change when beta is set to 0).
        self.edge_gamma = nn.Parameter(torch.tensor(float(edge_gamma_init)))
        self.edge_halfcount = float(edge_halfcount)
        self.last_edge_support = None
        self.last_edge_shrinkage = None
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _support_prior(
        supports: torch.Tensor | None,
        num_nodes: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if supports is None:
            return torch.zeros(num_nodes, num_nodes, device=device, dtype=dtype)
        support = supports.to(device=device, dtype=dtype)
        if support.dim() == 3:
            support = support.mean(dim=0)
        support = support.clamp_min(0.0)
        eye = torch.eye(num_nodes, device=device, dtype=torch.bool)
        support = support.masked_fill(eye, 0.0)
        return support / support.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)

    @staticmethod
    def _summarize_segments(
        latent: torch.Tensor,
        reliability: torch.Tensor,
        spans: Sequence[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, channels, nodes, _ = latent.shape
        level_sum = latent.new_zeros(batch, channels, nodes)
        trend_sum = latent.new_zeros(batch, channels, nodes)
        activity_sum = latent.new_zeros(batch, channels, nodes)
        observed_count = reliability.new_zeros(batch, nodes)
        pair_count = reliability.new_zeros(batch, nodes)
        possible_positions = 0
        for start, end in spans:
            values = latent[..., start:end]
            visible = reliability[..., start:end]
            possible_positions += end - start
            level_sum = level_sum + (values * visible.unsqueeze(1)).sum(dim=-1)
            observed_count = observed_count + visible.sum(dim=-1)
            if end - start < 2:
                continue
            pair_visible = visible[..., 1:] * visible[..., :-1]
            change = values[..., 1:] - values[..., :-1]
            trend_sum = trend_sum + (change * pair_visible.unsqueeze(1)).sum(dim=-1)
            activity_sum = activity_sum + (change.abs() * pair_visible.unsqueeze(1)).sum(dim=-1)
            pair_count = pair_count + pair_visible.sum(dim=-1)

        level = level_sum / observed_count.unsqueeze(1).clamp_min(1.0)
        trend = trend_sum / pair_count.unsqueeze(1).clamp_min(1.0)
        activity = activity_sum / pair_count.unsqueeze(1).clamp_min(1.0)
        coverage = observed_count / max(possible_positions, 1)
        return level, trend, activity, coverage

    @staticmethod
    def _masked_softmax(
        logits: torch.Tensor,
        reliability: torch.Tensor,
    ) -> torch.Tensor:
        """Softmax over time with fractional confidence and an all-hidden path."""
        reliability = reliability.clamp(0.0, 1.0)
        visible = reliability > 0
        weighted_logits = logits + reliability.clamp_min(1.0e-6).log().unsqueeze(-1)
        weighted_logits = weighted_logits.masked_fill(~visible.unsqueeze(-1), float("-inf"))
        finite_max = weighted_logits.amax(dim=2, keepdim=True)
        finite_max = torch.where(torch.isfinite(finite_max), finite_max, torch.zeros_like(finite_max))
        weights = torch.exp(weighted_logits - finite_max)
        weights = torch.where(visible.unsqueeze(-1), weights, torch.zeros_like(weights))
        return weights / weights.sum(dim=2, keepdim=True).clamp_min(1.0e-6)

    def _pool_segment(
        self,
        latent: torch.Tensor,
        reliability: torch.Tensor,
        start: int,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a multi-head learned trajectory summary for one segment."""
        batch, _, nodes, _ = latent.shape
        length = max(int(end - start), 0)
        if length <= 0:
            return (
                latent.new_zeros(batch, nodes, self.segment_dim),
                latent.new_zeros(batch, nodes),
            )

        # Relative positions make the representation portable across window
        # lengths and sampling frequencies.  FP32 keeps small confidence
        # differences visible under BF16 training.
        values = latent[..., start:end].float().permute(0, 2, 3, 1).contiguous()
        confidence = reliability[..., start:end].float().contiguous()
        position = torch.linspace(-1.0, 1.0, steps=length, device=latent.device, dtype=values.dtype)
        position = position.view(1, 1, length, 1).expand(batch, nodes, -1, -1)
        step_input = torch.cat((values, position, position.square()), dim=-1)
        values_proj = self.step_value(step_input).view(
            batch, nodes, length, self.temporal_heads, self.temporal_dim,
        )
        scores = self.step_score(step_input)
        weights = self._masked_softmax(scores, confidence)
        pooled = torch.einsum("bnlh,bnlhd->bnhd", weights, values_proj)
        pooled = pooled.reshape(batch, nodes, self.segment_dim)
        coverage = confidence.mean(dim=2).clamp(0.0, 1.0)
        return pooled, coverage

    def _aggregate_history_segments(
        self,
        summaries: list[torch.Tensor],
        coverages: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Learn which historical windows matter for each node and sample."""
        if not summaries:
            if coverages:
                reference = coverages[0]
                return (
                    reference.new_zeros(*reference.shape, self.segment_dim),
                    reference.new_zeros(reference.shape),
                )
            raise ValueError("At least one segment is required to aggregate history.")

        stack = torch.stack(summaries, dim=2)  # [B, N, segments, D]
        coverage = torch.stack(coverages, dim=2)  # [B, N, segments]
        count = stack.shape[2]
        order = torch.linspace(-1.0, 1.0, steps=count, device=stack.device, dtype=stack.dtype)
        order = order.view(1, 1, count, 1).expand(stack.shape[0], stack.shape[1], -1, -1)
        segment_input = torch.cat((stack, coverage.unsqueeze(-1), order), dim=-1)
        scores = self.segment_score(segment_input)
        weights = self._masked_softmax(scores, coverage)
        pooled = (weights * stack).sum(dim=2)
        # Report evidence independently of which historical segment is
        # preferred; this is a reliability feature, not a hand-written edge
        # score.
        pooled_coverage = coverage.mean(dim=2).clamp(0.0, 1.0)
        return pooled, pooled_coverage

    def _node_signature(self, latent: torch.Tensor, reliability: torch.Tensor) -> torch.Tensor:
        T = latent.shape[-1]
        if self.group_lengths and sum(self.group_lengths) != T:
            raise ValueError("Graph history group lengths must match the encoded time axis.")
        spans = _group_slices(self.group_lengths, T)
        with torch.autocast(device_type=latent.device.type, enabled=False):
            latent = latent.float()
            reliability = reliability.float()
            historical_summaries = []
            historical_coverages = []
            for start, end in spans[:-1]:
                summary, coverage = self._pool_segment(latent, reliability, start, end)
                historical_summaries.append(summary)
                historical_coverages.append(coverage)
            history, history_coverage = self._aggregate_history_segments(
                historical_summaries, historical_coverages,
            ) if historical_summaries else (
                latent.new_zeros(latent.shape[0], latent.shape[2], self.segment_dim),
                reliability.new_zeros(reliability.shape[0], reliability.shape[1]),
            )
            recent, recent_coverage = self._pool_segment(latent, reliability, *spans[-1])
            return torch.cat(
                (history, recent,
                 history_coverage.unsqueeze(-1), recent_coverage.unsqueeze(-1)),
                dim=-1,
            ).contiguous()

    def forward(
        self,
        latent: torch.Tensor,
        supports: torch.Tensor | None,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, _, N, _ = latent.shape
        if N == 1:
            return latent.new_ones((B, 1, 1))
        reliability = (1.0 - history_mask.float().mean(dim=1)).clamp(0.0, 1.0)
        signature = self._node_signature(latent, reliability)
        q = F.normalize(self.query(signature), dim=-1)
        k = F.normalize(self.key(signature), dim=-1)
        content_logits = torch.matmul(q, k.transpose(-1, -2)) / max(self.causal_temperature, 1.0e-3)

        receiver = self.node_receiver_embedding.to(device=latent.device, dtype=latent.dtype)
        sender = self.node_sender_embedding.to(device=latent.device, dtype=latent.dtype)
        node_bias = (receiver @ sender.t() / math.sqrt(receiver.shape[-1])).unsqueeze(0)

        static_graph = self._support_prior(supports, N, latent.device, latent.dtype)
        eye = torch.eye(N, device=latent.device, dtype=torch.bool).unsqueeze(0)
        # Co-visibility: how many steps of this window show both endpoints.
        # kappa in (0, 1]; log(kappa) = 0 means "no information", so beta = 0
        # Zero initialization recovers the unweighted baseline score.
        co_visible = torch.einsum("bnt,bmt->bnm", reliability, reliability)
        steps = max(reliability.shape[-1], 1)
        halfcount = max(self.edge_halfcount * steps, 1.0)
        kappa = (co_visible + 0.5) / (co_visible + halfcount)
        self.last_edge_support = kappa.detach()
        # Row-centred so the factor distinguishes edges within a receiver's
        # neighbourhood; an uncentred kappa is nearly a row constant on long
        # windows and cannot reallocate weight.
        kappa_centred = kappa / kappa.mean(dim=-1, keepdim=True).clamp_min(1.0e-6)
        self.last_edge_shrinkage = kappa_centred.detach()
        logits = (
            content_logits
            + node_bias
            + self.static_graph_weight * static_graph.unsqueeze(0)
            + self.edge_beta * kappa.clamp_min(1.0e-6).log()
        )
        logits = logits.masked_fill(eye, float("-inf"))

        graph = _topk_row_softmax(logits, min(self.k_neighbors, N - 1))
        dropped = self.dropout(graph)
        # Edge dropout must not leave a receiver without a probability row.
        graph = torch.where(dropped.sum(dim=-1, keepdim=True) > 0, dropped, graph)
        if self.edge_gamma != 0:
            graph = graph * kappa_centred.clamp_min(1.0e-6).pow(self.edge_gamma)
        return _row_normalize_graph(graph)


class OpenSystemADRPhysicsBlock(nn.Module):
    """Boundary-aware advection-diffusion-reaction update in latent space."""

    def __init__(
        self,
        channels: int,
        temporal_kernel: int,
        dropout: float,
        diffusion_init: float,
        advection_init: float,
        reaction_init: float,
        source_sink_init: float,
    ) -> None:
        super().__init__()
        padding = int(temporal_kernel) // 2
        # Initial rates enter only through the rate_head bias below.
        self.rate_head = nn.Sequential(
            nn.Conv2d(5, channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, 4, kernel_size=1),
        )
        self.diffusion_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.advection_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.reaction = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, channels, kernel_size=(1, temporal_kernel), padding=(0, padding)),
        )
        self.source_sink = nn.Sequential(
            nn.Conv2d(channels + 4, channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Tanh(),
        )
        self.balance_gate = nn.Sequential(
            nn.Conv2d(4, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.update_gate = nn.Sequential(
            nn.Conv2d(4 * channels + 4, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(dropout)

        nn.init.zeros_(self.rate_head[-1].weight)
        with torch.no_grad():
            self.rate_head[-1].bias.copy_(
                torch.tensor(
                    [
                        _softplus_inverse(diffusion_init),
                        _softplus_inverse(advection_init),
                        _softplus_inverse(reaction_init),
                        _softplus_inverse(source_sink_init),
                    ],
                    dtype=self.rate_head[-1].bias.dtype,
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        causal_graph: torch.Tensor,
        static_graph: torch.Tensor | None,
        history_mask: torch.Tensor,
        completion_confidence: torch.Tensor | None = None,
        gap_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask_context = history_mask.float().mean(dim=1, keepdim=True)
        confidence_context = 1.0 - mask_context
        if completion_confidence is None:
            completion_confidence = confidence_context
        if gap_context is None:
            gap_context = mask_context
        # A[i, j] receives from j: column sums measure use of each source.
        source_strength = causal_graph.sum(dim=-2).unsqueeze(1).unsqueeze(-1).expand(-1, 1, -1, x.shape[-1])
        # Row sums are always one; concentration is an informative row statistic.
        incoming_concentration = causal_graph.square().sum(dim=-1).unsqueeze(1).unsqueeze(-1).expand(-1, 1, -1, x.shape[-1])

        if static_graph is None:
            static_graph = x.new_zeros((x.shape[2], x.shape[2]))
        else:
            static_graph = static_graph.to(device=x.device, dtype=x.dtype)
            if static_graph.dim() == 3:
                static_graph = static_graph.mean(dim=0)
        static_graph = _row_normalize_graph(static_graph + torch.eye(x.shape[2], device=x.device, dtype=x.dtype))

        diffusion_neighbor = torch.einsum("nm,bcmt->bcnt", static_graph, x)
        diffusion = self.diffusion_proj(diffusion_neighbor - x)

        received_context = torch.einsum("bnm,bcmt->bcnt", causal_graph, x)
        reverse_context = torch.einsum("bmn,bcmt->bcnt", causal_graph, x)
        # Directed latent contrast, not a mass-conserving physical flux.
        advection = self.advection_proj(reverse_context - received_context)

        reaction_input = torch.cat((x, mask_context, confidence_context), dim=1)
        reaction = self.reaction(reaction_input)
        source_sink_input = torch.cat(
            (x, mask_context, confidence_context, source_strength, incoming_concentration),
            dim=1,
        )
        source_sink = self.source_sink(source_sink_input) * self.balance_gate(
            torch.cat((mask_context, confidence_context, source_strength, incoming_concentration), dim=1)
        )

        gate_input = torch.cat(
            (
                diffusion,
                advection,
                reaction,
                source_sink,
                mask_context,
                confidence_context,
                source_strength,
                incoming_concentration,
            ),
            dim=1,
        )
        gate = self.update_gate(gate_input)
        rate_context = torch.cat(
            (mask_context, confidence_context, completion_confidence, gap_context, source_strength),
            dim=1,
        )
        rates = F.softplus(self.rate_head(rate_context))
        update = (
            rates[:, 0:1] * diffusion
            + rates[:, 1:2] * advection
            + rates[:, 2:3] * reaction
            + rates[:, 3:4] * source_sink
        )

        return self.norm(x + self.dropout(gate * update))


class DataDrivenDynamicsBlock(nn.Module):
    """Learn unknown dynamics that are not fully covered by explicit ADR terms."""

    def __init__(
        self,
        channels: int,
        temporal_kernel: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = int(temporal_kernel) // 2
        self.local_temporal = nn.Sequential(
            nn.Conv2d(channels + 2, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, temporal_kernel), padding=(0, padding)),
            nn.GELU(),
        )
        self.context_query = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.context_key = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.context_value = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)
        self.out = nn.Sequential(
            nn.Conv2d(2 * hidden_dim + 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(dropout)
        self.last_attention = None

    def forward(
        self,
        x: torch.Tensor,
        graph: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_context = history_mask.float().mean(dim=1, keepdim=True)
        confidence_context = 1.0 - mask_context
        local = self.local_temporal(torch.cat((x, mask_context, confidence_context), dim=1))

        q = self.context_query(x).mean(dim=-1).transpose(1, 2)
        k = self.context_key(x).mean(dim=-1).transpose(1, 2)
        attn_logits = torch.matmul(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(-1, -2))
        graph_mask = graph.clamp_min(0.0)
        attn_logits = attn_logits + graph_mask.clamp_min(1.0e-6).log()
        # Reweight selected neighbors only; a zero graph edge is not a weak edge.
        attn_logits = attn_logits.masked_fill(graph_mask <= 0, float("-inf"))
        attn = F.softmax(attn_logits, dim=-1)
        self.last_attention = attn
        value = self.context_value(x)
        graph_context = torch.einsum("bnm,bcmt->bcnt", attn, value)

        update = self.out(torch.cat((local, graph_context, mask_context, confidence_context), dim=1))
        gate = self.gate(torch.cat((x, mask_context, confidence_context), dim=1))
        return self.norm(x + self.dropout(gate * update))




class BranchReliabilityHead(nn.Module):
    """Predict each branch's local error from its own state.

    The fusion gate could not learn which branch to trust: the fused output
    drove the gate towards 0.50 while a per-position oracle was 31% better
    (design/ABLATION_HANDOFF.md, 8.5.1). The gate has no input that says "this branch
    is unreliable here"; the two branch states are both derived from the same
    encoded input, so their disagreement is not the same thing.

    This head maps a branch state to a non-negative scalar per position, trained
    with the branch supervision so that it predicts that branch's own absolute
    error. At inference it gives the gate a reliability signal without targets.
    """

    def __init__(self, channels: int, temporal_kernel: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        padding = int(temporal_kernel) // 2
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, temporal_kernel), padding=(0, padding)),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # softplus keeps it non-negative; scaled to the standardised loss scale.
        return F.softplus(self.net(state))


class DualDynamicsFusion(nn.Module):
    """Symmetric, support-conditioned fusion of the two dynamics branches.

    F = Norm(g * (Up + Hp) + (1 - g) * (Ud + Hd)). Each branch keeps its own
    skip inside its gated share, so g == 1 and g == 0 recover the
    physics-only and data-only readouts exactly.
    """

    def __init__(
        self,
        channels: int,
        temporal_kernel: int,
        dropout: float = 0.1,
        init_physics_weight: float = 0.55,
        reliability_channels: int = 2,
    ) -> None:
        super().__init__()
        padding = int(temporal_kernel) // 2
        self.reliability_channels = int(reliability_channels)
        self.physics_align = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=(1, temporal_kernel), padding=(0, padding)),
        )
        self.data_align = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=(1, temporal_kernel), padding=(0, padding)),
        )
        # Inputs: both aligned states, mask, visibility, initial completion,
        # completion support rho, local gap density eta, edge-support summary,
        # the two-channel disagreement between the branches, and each branch's
        # predicted reliability (2 channels).
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(2 * channels + 9 + self.reliability_channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.global_bias = nn.Parameter(torch.tensor(_logit(init_physics_weight)))
        self.norm = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(dropout)

    def gate_inputs(
        self,
        physics: torch.Tensor,
        data: torch.Tensor,
        init: torch.Tensor,
        history_mask: torch.Tensor,
        completion_confidence: torch.Tensor | None = None,
        gap_context: torch.Tensor | None = None,
        edge_support: torch.Tensor | None = None,
        graph: torch.Tensor | None = None,
        reliability: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Conditioning tensor for the fusion gate.

        Shared by the full model and the branch ablations so every variant keeps
        the same input layout. ``edge_support`` is the co-visibility matrix; its
        mean over the receiver's edges and its minimum tell the gate how much of
        the graph in this window is backed by simultaneous observations.
        ``graph`` selects which edges are real when A has been row-sparsified.
        """
        mask_context = history_mask.float().mean(dim=1, keepdim=True)
        confidence_context = 1.0 - mask_context
        if completion_confidence is None:
            completion_confidence = confidence_context
        if gap_context is None:
            gap_context = mask_context
        init_context = init.mean(dim=1, keepdim=True)
        B, _, N, T = physics.shape
        if edge_support is None:
            edge_mean = physics.new_zeros((B, 1, N, T))
            edge_min = physics.new_zeros((B, 1, N, T))
        else:
            support = edge_support.to(device=physics.device, dtype=physics.dtype)
            if graph is not None:
                selected = (graph.to(device=physics.device, dtype=physics.dtype) > 0)
                counts = selected.sum(dim=-1, keepdim=True).clamp_min(1.0)
                edge_mean = (support * selected).sum(dim=-1, keepdim=True) / counts
                edge_min = support.masked_fill(~selected, 1.0).amin(dim=-1, keepdim=True)
                edge_min = torch.where(selected.any(dim=-1, keepdim=True), edge_min, torch.ones_like(edge_min))
            else:
                edge_mean = support.mean(dim=-1, keepdim=True)
                edge_min = support.amin(dim=-1, keepdim=True)
            edge_mean = edge_mean.unsqueeze(1).expand(-1, -1, -1, T)
            edge_min = edge_min.unsqueeze(1).expand(-1, -1, -1, T)
        difference = physics - data
        differ_mean = difference.mean(dim=1, keepdim=True)
        differ_abs = difference.abs().mean(dim=1, keepdim=True)
        if self.reliability_channels == 0:
            reliability_parts = ()
        elif reliability is None:
            reliability_parts = (physics.new_zeros((B, 1, N, T)), physics.new_zeros((B, 1, N, T)))
        else:
            # Lower predicted error must mean more weight, so the gate receives
            # the negated (log) predicted error rather than the raw value.
            reliability_parts = tuple(-r.clamp_min(1.0e-6).log() for r in reliability)
        return torch.cat(
            (physics, data, mask_context, confidence_context, init_context,
             completion_confidence, gap_context, edge_mean, edge_min, differ_mean, differ_abs,
             *reliability_parts),
            dim=1,
        )

    def forward(
        self,
        physics_state: torch.Tensor,
        data_state: torch.Tensor,
        init: torch.Tensor,
        history_mask: torch.Tensor,
        completion_confidence: torch.Tensor | None = None,
        gap_context: torch.Tensor | None = None,
        edge_support: torch.Tensor | None = None,
        graph: torch.Tensor | None = None,
        reliability: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        physics = self.physics_align(physics_state)
        data = self.data_align(data_state)
        gate_logits = self.fusion_gate(self.gate_inputs(
            physics, data, init, history_mask, completion_confidence, gap_context,
            edge_support=edge_support, graph=graph, reliability=reliability,
        ))
        gate = torch.sigmoid(gate_logits + self.global_bias)
        physics_share = self.dropout(physics) + physics_state
        data_share = self.dropout(data) + data_state
        fused = gate * physics_share + (1.0 - gate) * data_share
        return self.norm(fused), gate


class CausalOpenDualDynamicsLayer(nn.Module):
    """Share one input-adaptive graph across the two dynamics and decoder."""

    def __init__(
        self,
        channels: int,
        num_nodes: int,
        temporal_kernel: int,
        propagation_steps: int,
        k_neighbors: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        diffusion_init: float = 0.15,
        advection_init: float = 0.10,
        reaction_init: float = 0.20,
        source_sink_init: float = 0.08,
        causal_temperature: float = 0.7,
        static_graph_weight: float = 0.35,
        dual_fusion_init: float = 0.55,
        group_lengths: Sequence[int] = (),
        edge_beta_init: float = 0.0,
        edge_gamma_init: float = 0.0,
        edge_halfcount: float = 0.05,
        reliability_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.graph_constructor = CausalGraphConstructor(
            channels=channels,
            num_nodes=num_nodes,
            k_neighbors=k_neighbors,
            hidden_dim=hidden_dim,
            dropout=dropout,
            causal_temperature=causal_temperature,
            static_graph_weight=static_graph_weight,
            group_lengths=group_lengths,
            edge_beta_init=edge_beta_init,
            edge_gamma_init=edge_gamma_init,
            edge_halfcount=edge_halfcount,
        )
        self.reliability_enabled = bool(reliability_enabled)
        self.reliability_heads = (
            nn.ModuleList([
                BranchReliabilityHead(channels, temporal_kernel, hidden_dim, dropout)
                for _ in range(2)
            ])
            if self.reliability_enabled
            else None
        )
        self.physics_blocks = nn.ModuleList(
            [
                OpenSystemADRPhysicsBlock(
                    channels=channels,
                    temporal_kernel=temporal_kernel,
                    dropout=dropout,
                    diffusion_init=diffusion_init,
                    advection_init=advection_init,
                    reaction_init=reaction_init,
                    source_sink_init=source_sink_init,
                )
                for _ in range(max(int(propagation_steps), 1))
            ]
        )
        self.data_blocks = nn.ModuleList(
            [
                DataDrivenDynamicsBlock(
                    channels=channels,
                    temporal_kernel=temporal_kernel,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(max(int(propagation_steps), 1))
            ]
        )
        self.fusion = DualDynamicsFusion(
            channels=channels,
            temporal_kernel=temporal_kernel,
            dropout=dropout,
            init_physics_weight=dual_fusion_init,
            reliability_channels=2 if self.reliability_enabled else 0,
        )
        self.temporal_reduce = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, temporal_kernel), padding=(0, temporal_kernel // 2)),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=1),
        )
        self.last_graph = None
        self.last_fusion_gate = None
        self.last_branch_states = None
        self.last_branch_reliability = None

    def forward(
        self,
        x: torch.Tensor,
        supports: torch.Tensor | None,
        history_mask: torch.Tensor,
        init: torch.Tensor,
        completion_confidence: torch.Tensor | None = None,
        gap_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        causal_graph = self.graph_constructor(x, supports, history_mask)
        self.last_graph = causal_graph
        static_graph = supports
        physics_state = x
        data_state = x
        for physics_block, data_block in zip(self.physics_blocks, self.data_blocks):
            physics_state = physics_block(
                physics_state,
                causal_graph,
                static_graph,
                history_mask,
                completion_confidence=completion_confidence,
                gap_context=gap_context,
            )
            data_state = data_block(data_state, causal_graph, history_mask)

        data_state = data_state + torch.einsum("bnm,bcmt->bcnt", causal_graph, data_state) * 0.1

        reliability = None
        if self.reliability_heads is not None:
            reliability = (
                self.reliability_heads[0](physics_state),
                self.reliability_heads[1](data_state),
            )
        self.last_branch_reliability = reliability
        fused_state, fusion_gate = self.fusion(
            physics_state,
            data_state,
            init,
            history_mask,
            completion_confidence=completion_confidence,
            gap_context=gap_context,
            edge_support=self.graph_constructor.last_edge_support,
            graph=causal_graph,
            reliability=reliability,
        )
        self.last_fusion_gate = fusion_gate
        self.last_branch_states = (physics_state, data_state)
        decoded = self.temporal_reduce(fused_state)
        return fused_state, causal_graph, decoded


class PDEImputationDecoder(nn.Module):
    """Decode PDE output as a physical prior plus nonlinear residual."""

    def __init__(
        self,
        c_in: int,
        latent_channels: int,
        tem_size: int,
        imputation_steps: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pde_projection = nn.Linear(tem_size, imputation_steps)
        residual_channels = 2 * latent_channels + int(c_in) + 4
        self.residual_feature = nn.Sequential(
            nn.Conv2d(residual_channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
        )
        self.residual_signal = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.residual_projection = nn.Linear(tem_size, imputation_steps)
        self.residual_gate = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _spatial_context(latent: torch.Tensor, spatial_graph: torch.Tensor | None) -> torch.Tensor:
        if spatial_graph is None:
            return latent
        spatial_graph = spatial_graph.to(device=latent.device, dtype=latent.dtype)
        if spatial_graph.dim() != 3:
            raise ValueError("The decoder requires one [batch, target, source] window graph.")
        return torch.einsum("bnm,bcmt->bcnt", spatial_graph, latent)

    def forward(
        self,
        decoded: torch.Tensor,
        latent: torch.Tensor,
        init: torch.Tensor,
        mask: torch.Tensor,
        gap_context: torch.Tensor,
        spatial_graph: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pde_signal = decoded.squeeze(1)
        pde_prediction = self.pde_projection(pde_signal)

        mask_context = mask.float().mean(dim=1, keepdim=True)
        confidence_context = 1.0 - mask_context
        graph_latent = self._spatial_context(latent, spatial_graph)
        residual_input = torch.cat(
            (latent, graph_latent, decoded, init, mask_context, gap_context, confidence_context),
            dim=1,
        )
        residual_hidden = self.residual_feature(residual_input)
        residual_signal = self.residual_signal(residual_hidden).squeeze(1)
        gate_input = torch.cat((mask_context, gap_context, confidence_context), dim=1)
        residual = self.residual_projection(residual_signal)
        residual_scale = self.residual_gate(gate_input).squeeze(1).mean(dim=-1, keepdim=True)
        return pde_prediction + residual * residual_scale, pde_prediction


class CausalADRImputer(nn.Module):
    """Mask-aware ADR-inspired graph imputer; legacy public class name retained."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        num_nodes: int,
        week: int,
        day: int,
        recent: int,
        K: int,
        Kt: int,
        imputation_steps: int,
        hidden_dim: int = 64,
        k_neighbors: int = 10,
        dropout: float = 0.1,
        adr_diffusion_init: float = 0.15,
        adr_advection_init: float = 0.10,
        adr_reaction_init: float = 0.20,
        adr_source_sink_init: float = 0.08,
        adr_causal_temperature: float = 0.7,
        adr_static_graph_weight: float = 0.35,
        dual_fusion_init: float = 0.55,
        week_unit: int | None = None,
        day_unit: int | None = None,
        edge_beta_init: float = 0.0,
        edge_gamma_init: float = 0.0,
        edge_halfcount: float = 0.05,
        reliability_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.tem_size = week + day + recent
        self.week = week
        self.day = day
        self.recent = recent
        self.imputation_steps = imputation_steps
        if imputation_steps <= 0 or recent <= 0 or week < 0 or day < 0:
            raise ValueError("Window lengths must be positive, with non-negative historical lengths.")
        if week % imputation_steps or day % imputation_steps:
            raise ValueError("Historical inputs must contain complete windows of imputation_steps.")
        history_groups = tuple(
            [imputation_steps] * (week // imputation_steps)
            + [imputation_steps] * (day // imputation_steps)
            + [recent]
        )
        candidate_groups = history_groups
        if week_unit is not None and day_unit is not None:
            weeks, days = week // imputation_steps, day // imputation_steps
            offsets = (
                [-int(week_unit) * i for i in range(weeks, 0, -1)]
                + [-int(day_unit) * i for i in range(days, 0, -1)]
                + [0]
            )
            candidate_groups = _contiguous_group_lengths(history_groups, offsets)
        self.candidate_groups = candidate_groups
        self._pde_prediction = None
        self._init_prediction = None
        self._branch_predictions = None

        self.input_encoder = MaskAwareInputEncoder(
            c_in=c_in,
            hidden_channels=c_out,
            num_nodes=num_nodes,
            tem_size=self.tem_size,
            group_lengths=history_groups,
            dropout=dropout,
            candidate_group_lengths=candidate_groups,
        )
        self.physics_layer = CausalOpenDualDynamicsLayer(
            channels=c_out,
            num_nodes=num_nodes,
            temporal_kernel=Kt,
            propagation_steps=K,
            k_neighbors=k_neighbors,
            hidden_dim=hidden_dim,
            dropout=dropout,
            diffusion_init=adr_diffusion_init,
            advection_init=adr_advection_init,
            reaction_init=adr_reaction_init,
            source_sink_init=adr_source_sink_init,
            causal_temperature=adr_causal_temperature,
            static_graph_weight=adr_static_graph_weight,
            dual_fusion_init=dual_fusion_init,
            # Each historical window is a continuous segment. Multiple week/day
            # windows must not be treated as a single uninterrupted sequence.
            group_lengths=history_groups,
            edge_beta_init=edge_beta_init,
            edge_gamma_init=edge_gamma_init,
            edge_halfcount=edge_halfcount,
            reliability_enabled=reliability_enabled,
        )
        self.imp_decoder = PDEImputationDecoder(
            c_in=c_in,
            latent_channels=c_out,
            tem_size=self.tem_size,
            imputation_steps=imputation_steps,
            dropout=dropout,
        )

    def _run_backbone(self, x_w, x_w_mask, x_d, x_d_mask, x_r, x_r_mask, supports):
        values, mask, _ = _concat_history(x_w, x_w_mask, x_d, x_d_mask, x_r, x_r_mask)
        encoded, init, gap_context, completion_confidence = self.input_encoder(values, mask, supports)
        latent, spatial_adj, decoded = self.physics_layer(
            encoded,
            supports,
            mask,
            init,
            completion_confidence=completion_confidence,
            gap_context=gap_context,
        )
        return decoded, spatial_adj, latent, init, mask, gap_context

    def forward(self, x_w, x_w_mask, x_d, x_d_mask, x_r, x_r_mask, supports):
        decoded, spatial_adj, latent, init, mask, gap_context = self._run_backbone(
            x_w, x_w_mask, x_d, x_d_mask, x_r, x_r_mask, supports,
        )

        imputation_prediction, pde_prediction = self.imp_decoder(
            decoded,
            latent,
            init,
            mask,
            gap_context,
            spatial_graph=spatial_adj,
        )
        self._pde_prediction = pde_prediction
        # Initial completion of the current window, supervised by its own term.
        self._init_prediction = init[:, 0, :, -self.imputation_steps:]
        self._branch_predictions = self._read_branches()
        reliability = getattr(self.physics_layer, "last_branch_reliability", None)
        self._branch_reliability = (
            None if reliability is None else
            tuple(r[..., -self.imputation_steps:] for r in reliability)
        )
        # State-level conditional gate; supervised by the gate-ranking term.
        self._branch_gate = self.physics_layer.last_fusion_gate
        return imputation_prediction, spatial_adj, latent

    def _read_branches(self):
        """Read each branch through the same base path the fused state uses.

        Returns (physics, data) predictions of shape [B, N, W], or None when a
        branch ablation removed one of the states. The readout adds no
        parameters, so the branch losses only change what the two stacks learn.
        """
        states = getattr(self.physics_layer, "last_branch_states", None)
        if states is None:
            return None
        layer = self.physics_layer
        with torch.autocast(device_type=states[0].device.type, enabled=False):
            # P0 maps the window axis T -> W, so project first and slice after.
            return tuple(
                self.imp_decoder.pde_projection(
                    layer.temporal_reduce(state.float()).squeeze(1))[..., -self.imputation_steps:]
                for state in states
            )
