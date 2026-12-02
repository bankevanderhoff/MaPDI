"""Architectural ablation variants of the MaPDI model.

`model.py` is never modified. Each variant replaces exactly one factor and
keeps every other path identical to the full model, so the difference between a
variant and the full model has a single explanation. Removing a branch also
removes parameters, so `data_data` is provided as the equal-capacity control
for the physics branch, and the checker reports parameter counts.

Variants
--------
full                    the frozen model
static_prior_graph      A := row-top-k of the static prior S; isolated rows get a
                        self-loop. S keeps its front-end and diffusion roles.
learned_static_graph    A from node embeddings + static prior only, without any
                        window-content term; identical for every input at eval.
physics_only            data branch removed; readout Norm(Align_p(Hp) + Hp)
data_only               physics branch removed; readout Norm(Align_d(Hd*) + Hd*)
data_data               physics branch replaced by a second data branch
global_fusion           one learnable scalar gamma instead of the conditional gate
no_prefill              missing positions set to 0 (the training mean after
                        standardisation); candidates and their support closed
linear_prefill          initial completion from anchor interpolation only;
                        candidates and their support closed
uniform_prefill         every supported candidate weighted 1/k instead of the
                        learned router; candidates and support kept
no_support_routing      zero-support candidates stay in the softmax
no_init_loss            lambda_init = 0 (config only)
no_historical_mask      train_mask_historical_prob = 0 (config only)
"""
from __future__ import annotations

import copy
from typing import Callable

import torch
import torch.nn.functional as F

import model as base
from model import _observed_only, _row_normalize_graph, _topk_row_softmax

FULL = "full"
GRAPH_VARIANTS = {"static_prior_graph", "learned_static_graph"}
BRANCH_VARIANTS = {"physics_only", "data_only", "data_data"}
PREFILL_VARIANTS = {"no_prefill", "linear_prefill", "uniform_prefill", "no_support_routing"}
CONFIG_VARIANTS = {"no_init_loss", "no_historical_mask"}
GRAPH_CONFIDENCE_VARIANTS = {"no_edge_confidence"}
RELIABILITY_VARIANTS = {"no_reliability"}
GATE_SUPERVISION_VARIANTS = {"no_gate_supervision"}
ALL_VARIANTS = (
    tuple([FULL])
    + tuple(sorted(GRAPH_VARIANTS))
    + tuple(sorted(GRAPH_CONFIDENCE_VARIANTS))
    + tuple(sorted(GATE_SUPERVISION_VARIANTS))
    + tuple(sorted(RELIABILITY_VARIANTS))
    + tuple(sorted(BRANCH_VARIANTS))
    + ("global_fusion",)
    + tuple(sorted(PREFILL_VARIANTS))
    + tuple(sorted(CONFIG_VARIANTS))
)
_NEG = -1.0e4  # finite stand-in for -inf: safe under bf16 and keeps gradients defined


def config_overrides(variant: str) -> dict:
    """Config keys a variant changes; everything else stays at the frozen values."""
    if variant == "no_init_loss":
        return {"phio_lambda_init": 0.0}
    if variant == "no_historical_mask":
        return {"train_mask_historical_prob": 0.0}
    if variant == "no_gate_supervision":
        return {"phio_lambda_gate": 0.0}
    if variant == "no_reliability":
        # Changing the flag changes the gate's input width, so the variant is
        # built without the heads rather than being patched afterwards.
        return {"reliability_enabled": False, "phio_lambda_reliability": 0.0}
    return {}


def apply_edge_confidence_variant(model) -> None:
    """Remove the co-visibility term from the graph score.

    beta is a single scalar; setting it to zero and freezing it removes exactly
    the one factor this variant is about. The remaining graph is the full
    model's, so a difference cannot come from a different score function.
    """
    constructor = model.physics_layer.graph_constructor
    with torch.no_grad():
        constructor.edge_beta.fill_(0.0)
        constructor.edge_gamma.fill_(0.0)
    constructor.edge_beta.requires_grad_(False)
    constructor.edge_gamma.requires_grad_(False)
    # Keep the frozen parameters so the state-dict layout matches the full model.
    constructor.edge_beta_frozen = True


# --------------------------------------------------------------------- graph
def relation_and_orphans(constructor, supports, num_nodes: int, device, dtype, learned: bool):
    """Candidate relations per receiver and the receivers that have none.

    The prior-only variant only keeps positive static relations. The learned
    variant ranks by node-embedding affinity, so every receiver except itself is
    a candidate and a receiver is orphaned only when N == 1.
    """
    eye = torch.eye(num_nodes, device=device, dtype=torch.bool)
    prior = constructor._support_prior(supports, num_nodes, device, dtype)
    if learned:
        receiver = constructor.node_receiver_embedding.to(device=device, dtype=dtype)
        sender = constructor.node_sender_embedding.to(device=device, dtype=dtype)
        relation = (receiver @ sender.t()) / (receiver.shape[-1] ** 0.5) + constructor.static_graph_weight * prior
        allowed = ~eye
    else:
        relation = prior
        allowed = (prior > 0) & ~eye
    return relation, ~allowed.any(dim=-1)


def build_static_graph(constructor, supports, num_nodes: int, device, dtype, learned: bool) -> torch.Tensor:
    """[1, N, N] graph that does not depend on the input window.

    Self-loops are excluded unless a receiver has no candidate relation at all;
    that receiver then keeps a self-loop, so its row stays a distribution and the
    masked attention downstream stays finite.
    """
    eye = torch.eye(num_nodes, device=device, dtype=torch.bool)
    relation, orphan = relation_and_orphans(constructor, supports, num_nodes, device, dtype, learned)
    allowed = (relation > 0) & ~eye if not learned else ~eye
    allowed = allowed | (eye & orphan.unsqueeze(-1))
    masked = relation.masked_fill(~allowed, float("-inf"))
    k = min(constructor.k_neighbors, num_nodes - 1)
    values, index = masked.topk(k, dim=-1)
    # Rows with fewer than k candidates pad with -inf; their weight is exactly 0.
    weights = torch.softmax(values, dim=-1)
    weights = torch.where(torch.isfinite(values), weights, torch.zeros_like(weights))
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    graph = torch.zeros_like(relation)
    graph.scatter_(-1, index, weights)
    constructor.last_orphan_mask = orphan
    return _row_normalize_graph(graph.unsqueeze(0))


def apply_graph_variant(model, variant: str) -> None:
    constructor = model.physics_layer.graph_constructor
    learned = variant == "learned_static_graph"
    cache = {"key": None, "graph": None}

    def forward(latent, supports, history_mask):
        # Static means independent of the window. The learned variant is rebuilt
        # every call so its embeddings keep receiving gradients; the prior-only
        # variant has no parameters and is cached.
        if learned:
            graph = build_static_graph(constructor, supports, latent.shape[2], latent.device, latent.dtype, True)
            return graph.expand(latent.shape[0], -1, -1)
        signature = (latent.device, latent.dtype)
        if cache["graph"] is None or cache["key"] != signature:
            cache["graph"] = build_static_graph(
                constructor, supports, latent.shape[2], latent.device, latent.dtype, False).detach()
            cache["key"] = signature
        return cache["graph"].expand(latent.shape[0], -1, -1)

    constructor.forward = forward
    # The window-content networks are the removed factor in both variants.
    for name in ("step_value", "step_score", "segment_score", "query", "key"):
        delattr(constructor, name)
    if not learned:
        delattr(constructor, "node_receiver_embedding")
        delattr(constructor, "node_sender_embedding")


# --------------------------------------------------------------------- branches
def _fuse_single(layer, state: torch.Tensor, aligned: torch.Tensor) -> torch.Tensor:
    fusion = layer.fusion
    return fusion.norm(fusion.dropout(aligned) + state)


def _branch_forward(layer, single: str | None, data_data: bool) -> Callable:
    def forward(x, supports, history_mask, init, completion_confidence=None, gap_context=None):
        graph = layer.graph_constructor(x, supports, history_mask)
        if single == "physics_only":
            state = x
            for block in layer.physics_blocks:
                state = block(state, graph, supports, history_mask,
                              completion_confidence=completion_confidence, gap_context=gap_context)
            fused = _fuse_single(layer, state, layer.fusion.physics_align(state))
        elif single == "data_only":
            state = x
            for block in layer.data_blocks:
                state = block(state, graph, history_mask)
            state = state + torch.einsum("bnm,bcmt->bcnt", graph, state) * 0.1
            fused = _fuse_single(layer, state, layer.fusion.data_align(state))
        else:
            assert data_data
            first, second = x, x
            for block_a, block_b in zip(layer.data_blocks, layer.second_data_blocks):
                first = block_a(first, graph, history_mask)
                second = block_b(second, graph, history_mask)
            first = first + torch.einsum("bnm,bcmt->bcnt", graph, first) * 0.1
            second = second + torch.einsum("bnm,bcmt->bcnt", graph, second) * 0.1
            # Same conditional gate and same two alignments as the full model;
            # only the physics stack is swapped for a second data stack.
            fusion = layer.fusion
            aligned_first, aligned_second = fusion.physics_align(first), fusion.data_align(second)
            # Same conditioning layout as the full model, computed by the model
            # itself so a gate-input change never desynchronises the ablation.
            gate = torch.sigmoid(fusion.fusion_gate(fusion.gate_inputs(
                aligned_first, aligned_second, init, history_mask,
                completion_confidence, gap_context,
                edge_support=layer.graph_constructor.last_edge_support, graph=graph,
            )) + fusion.global_bias)
            fused = fusion.norm(
                gate * (fusion.dropout(aligned_first) + first)
                + (1.0 - gate) * (fusion.dropout(aligned_second) + second))
        return fused, graph, layer.temporal_reduce(fused)

    return forward


def apply_branch_variant(model, variant: str) -> None:
    layer = model.physics_layer
    fusion = layer.fusion
    if variant == "data_data":
        layer.second_data_blocks = copy.deepcopy(layer.data_blocks)
        layer.forward = _branch_forward(layer, None, True)
        del layer.physics_blocks
        return
    single = "physics_only" if variant == "physics_only" else "data_only"
    layer.forward = _branch_forward(layer, single, False)
    # No conditional gate remains, so neither the gate network nor its bias is used.
    del fusion.fusion_gate
    del fusion.global_bias
    if single == "physics_only":
        del layer.data_blocks
        del fusion.data_align
    else:
        del layer.physics_blocks
        del fusion.physics_align


# --------------------------------------------------------------------- fusion
def apply_global_fusion(model) -> None:
    fusion = model.physics_layer.fusion

    def forward(physics_state, data_state, init, history_mask, completion_confidence=None, gap_context=None,
                edge_support=None, graph=None, reliability=None):
        # A global gate has no conditioning, so the new inputs are ignored by design.
        physics = fusion.physics_align(physics_state)
        data = fusion.data_align(data_state)
        gate = torch.sigmoid(fusion.global_bias)  # one scalar for every sample, node, time, channel
        fused = gate * (fusion.dropout(physics) + physics_state) + (1.0 - gate) * (fusion.dropout(data) + data_state)
        return fusion.norm(fused), gate.expand_as(physics_state)

    fusion.forward = forward
    del fusion.fusion_gate


# --------------------------------------------------------------------- prefill
def _prefill_outputs(layer, values, mask, supports):
    """Candidates and supports of the full layer, without the routing step."""
    observed = _observed_only(values, mask)
    confidence = (1.0 - mask.float()).clamp(0.0, 1.0)
    interpolation, interpolation_conf = layer._interpolation_prior(observed, confidence)
    fallback = layer._fallback_candidate(observed, confidence)
    temporal, missing_distance, temporal_conf = layer._temporal_candidate(observed, confidence)
    spatial, spatial_conf = layer._spatial_candidate(observed, confidence, supports)
    phase, phase_conf = layer._phase_candidate(observed, confidence)
    return dict(observed=observed, confidence=confidence, interpolation=interpolation,
                interpolation_conf=interpolation_conf, fallback=fallback, temporal=temporal,
                temporal_conf=temporal_conf, spatial=spatial, spatial_conf=spatial_conf,
                phase=phase, phase_conf=phase_conf, missing_distance=missing_distance)


def _prefill_gate_input(layer, values, mask, cand, supports):
    observed, confidence = cand["observed"], cand["confidence"]
    gap_context = layer._local_gap_context(mask)
    spatial_c = layer._spatial_candidate(observed, confidence, supports)[1]
    parts = (
        observed, mask.float(), cand["temporal"], cand["spatial"], cand["interpolation"], cand["fallback"],
        cand["phase"], cand["missing_distance"], confidence.mean(dim=1, keepdim=True), gap_context,
        cand["spatial_conf"].mean(dim=1, keepdim=True), layer._time_index(values),
        *layer._cycle_features(values), cand["spatial_conf"], cand["temporal_conf"],
        cand["interpolation_conf"], cand["phase_conf"],
    )
    return torch.cat(parts, dim=1), gap_context


def apply_prefill_variant(model, variant: str) -> None:
    """Replace the routing step of the completion layer.

    The layer's own forward is not called, so the router never runs and its
    parameters are removed where the variant does not use it. Every variant
    returns the same 14-tuple layout as the full layer.
    """
    layer = model.input_encoder.completion
    removes_router = variant in {"no_prefill", "linear_prefill"}

    def forward(values, mask, supports):
        cand = _prefill_outputs(layer, values, mask, supports)
        missing = mask > 0
        gap_context = layer._local_gap_context(mask)
        if variant == "no_prefill":
            completed = torch.where(missing, torch.zeros_like(cand["observed"]), cand["observed"])
            stack = torch.zeros_like(cand["observed"]).unsqueeze(2).expand(-1, -1, 5, -1, -1).contiguous()
            confidences = [torch.zeros_like(cand["observed"]) for _ in range(3)]
            completion_confidence = torch.where(missing, torch.zeros_like(cand["observed"]),
                                                torch.ones_like(cand["observed"]))
        elif variant == "linear_prefill":
            completed = torch.where(missing, cand["interpolation"], cand["observed"])
            zeros = torch.zeros_like(cand["observed"])
            stack = torch.stack((zeros, zeros, cand["interpolation"], zeros, zeros), dim=2)
            confidences = [zeros, zeros, zeros]
            completion_confidence = torch.where(missing, cand["interpolation_conf"],
                                                torch.ones_like(cand["interpolation_conf"]))
        else:
            gate_input, gap_context = _prefill_gate_input(layer, values, mask, cand, supports)
            B, C, N, T = values.shape
            logits = layer.gate(gate_input).view(B, C, 5, N, T)
            prior = torch.stack((cand["temporal_conf"], cand["spatial_conf"], cand["interpolation_conf"],
                                 cand["phase_conf"], cand["confidence"].mean(dim=-1, keepdim=True)
                                 .expand_as(cand["confidence"])), dim=2)
            if variant == "no_support_routing":
                weights = F.softmax(logits, dim=2)
            else:  # uniform over supported candidates
                allowed = prior > 0
                allowed[:, :, -1] = True
                weights = allowed.float() / allowed.float().sum(dim=2, keepdim=True).clamp_min(1.0)
            stack = torch.stack((cand["temporal"], cand["spatial"], cand["interpolation"],
                                 cand["phase"], cand["fallback"]), dim=2)
            completed = torch.where(missing, (weights * stack).sum(dim=2), cand["observed"])
            completion_confidence = (weights * prior).sum(dim=2)
            completion_confidence = torch.where(missing, completion_confidence,
                                                torch.ones_like(completion_confidence)).clamp(0.0, 1.0)
            confidences = [cand["spatial_conf"], cand["temporal_conf"], cand["phase_conf"]]
        hour_sin, hour_cos = layer._cycle_features(values)
        temporal, spatial, interpolation, fallback, phase = [stack[:, :, i] for i in range(5)]
        return (
            completed, temporal, spatial, interpolation, fallback, phase,
            cand["missing_distance"], gap_context,
            confidences[0], confidences[1], confidences[2],
            hour_sin, hour_cos, completion_confidence,
        )

    layer.forward = forward
    if removes_router:
        del layer.gate


# --------------------------------------------------------------------- entry point
def apply_variant(model, variant: str):
    if variant == FULL:
        return model
    if variant in GRAPH_VARIANTS:
        apply_graph_variant(model, variant)
    elif variant in GRAPH_CONFIDENCE_VARIANTS:
        apply_edge_confidence_variant(model)
    elif variant in BRANCH_VARIANTS:
        apply_branch_variant(model, variant)
    elif variant == "global_fusion":
        apply_global_fusion(model)
    elif variant in PREFILL_VARIANTS:
        apply_prefill_variant(model, variant)
    elif (variant not in CONFIG_VARIANTS and variant not in GATE_SUPERVISION_VARIANTS
          and variant not in RELIABILITY_VARIANTS):
        raise KeyError(f"Unknown variant: {variant}")
    return model
