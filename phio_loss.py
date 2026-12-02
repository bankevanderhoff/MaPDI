"""Three-term objective for the ADR-inspired graph imputer.

The final objective is

    L = L_final + lambda_prior * L_prior + lambda_init * L_init
        + lambda_physics * L_physics + lambda_data * L_data
        + lambda_gate * L_gate

where all terms use the same target mask:

* L_final: masked SmoothL1 loss for the final imputation prediction.
* L_prior: masked SmoothL1 loss for the PDE-prior prediction before residual
  correction.
* L_init: masked SmoothL1 loss for the missingness-aware initial completion
  of the current window. It gives the candidate routing its own target
  instead of learning only through downstream gradients.
* L_physics / L_data: each dynamics branch must also predict the target on its
  own. Without them the two stacks are only trained through the fused output,
  so the gate never has a reason to prefer one over the other.
* L_gate: the gate is trained towards the branch that is actually more accurate
  at that position, sigmoid((e_data - e_physics) / tau). The target is detached:
  it grades the gate, it does not move the branches. This is what makes the
  claimed mechanism ("the gate follows local reliability") testable: if the
  trained gate does not correlate with (e_data - e_physics) on the test split,
  the mechanism claim fails and the gate must be described as a fixed mix.

The prior term is deep supervision for the decoder's prior path. It is not a
discretized PDE residual because the current model does not expose physical
coordinates, coefficients, or an explicit ADR operator in the output space.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PHIOLoss(nn.Module):
    """Final imputation supervision plus prior-path and initialization terms."""

    def __init__(
        self,
        lambda_prior: float = 0.05,
        beta: float = 0.5,
        lambda_init: float = 0.0,
        lambda_physics: float = 0.0,
        lambda_data: float = 0.0,
        lambda_gate: float = 0.0,
        lambda_reliability: float = 0.0,
        gate_temperature: float = 0.5,
    ) -> None:
        super().__init__()
        for name, value in (("lambda_prior", lambda_prior), ("lambda_init", lambda_init),
                            ("lambda_physics", lambda_physics), ("lambda_data", lambda_data),
                            ("lambda_gate", lambda_gate), ("lambda_reliability", lambda_reliability)):
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value!r}")
        self.lambda_prior = float(lambda_prior)
        self.lambda_init = float(lambda_init)
        self.lambda_physics = float(lambda_physics)
        self.lambda_data = float(lambda_data)
        self.lambda_gate = float(lambda_gate)
        self.lambda_reliability = float(lambda_reliability)
        self.gate_temperature = float(gate_temperature)
        self.beta = float(beta)

    def _masked_smooth_l1(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = mask > 0
        if not torch.any(valid):
            return prediction.sum() * 0.0
        return F.smooth_l1_loss(
            prediction[valid],
            target[valid],
            beta=self.beta,
            reduction="mean",
        )

    def _gate_term(
        self,
        branch_predictions: tuple[torch.Tensor, torch.Tensor],
        gate: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Rank the gate towards the branch that is more accurate at that position.

        gate is [B, C, N, W]; branch predictions are [B, N, W]. The per-position
        branch errors use the mean absolute error over channels so both branches
        and the gate speak about the same quantity.
        """
        physics, data = branch_predictions
        error_physics = (physics - target).abs().detach()
        error_data = (data - target).abs().detach()
        preferred = torch.sigmoid((error_data - error_physics) / max(self.gate_temperature, 1.0e-6))
        steps = target.shape[-1]
        gate_position = gate.float().mean(dim=1)
        if gate_position.shape[-1] != steps:
            # The gate spans the whole input; the target is the current window.
            gate_position = gate_position[..., -steps:]
        valid = mask > 0
        if not torch.any(valid):
            return gate_position.sum() * 0.0
        eps = 1.0e-6
        logit = gate_position.clamp(eps, 1.0 - eps)
        bce = -(preferred * logit.log() + (1.0 - preferred) * (1.0 - logit).log())
        return bce[valid].mean()

    def _reliability_term(
        self,
        reliability: tuple[torch.Tensor, torch.Tensor],
        branch_predictions: tuple[torch.Tensor, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Each reliability map predicts its own branch's absolute error.

        Only the target is detached; the head learns to rank its branch's
        positions, which is what the gate needs. Without this term the gate has
        no local reliability input and settles at the blended optimum.
        """
        valid = mask > 0
        if not torch.any(valid):
            return reliability[0].sum() * 0.0
        total = reliability[0].sum() * 0.0
        for predicted, branch in zip(reliability, branch_predictions):
            if predicted.dim() == branch.dim() + 1:
                predicted = predicted.squeeze(1)  # [B, 1, N, W] -> [B, N, W]
            actual = (branch.detach() - target).abs()
            total = total + F.smooth_l1_loss(predicted[valid], actual[valid], beta=self.beta, reduction="mean")
        return total * 0.5

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        pde_prediction: torch.Tensor | None = None,
        init_prediction: torch.Tensor | None = None,
        branch_predictions: tuple[torch.Tensor, torch.Tensor] | None = None,
        branch_gate: torch.Tensor | None = None,
        branch_reliability: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        loss = self._masked_smooth_l1(prediction, target, mask)
        if pde_prediction is not None and self.lambda_prior > 0:
            loss = loss + self.lambda_prior * self._masked_smooth_l1(pde_prediction, target, mask)
        if init_prediction is not None and self.lambda_init > 0:
            loss = loss + self.lambda_init * self._masked_smooth_l1(init_prediction, target, mask)
        if branch_predictions is not None:
            physics, data = branch_predictions
            if self.lambda_physics > 0:
                loss = loss + self.lambda_physics * self._masked_smooth_l1(physics, target, mask)
            if self.lambda_data > 0:
                loss = loss + self.lambda_data * self._masked_smooth_l1(data, target, mask)
        if branch_gate is not None and branch_predictions is not None and self.lambda_gate > 0:
            loss = loss + self.lambda_gate * self._gate_term(branch_predictions, branch_gate, target, mask)
        if branch_reliability is not None and branch_predictions is not None and self.lambda_reliability > 0:
            loss = loss + self.lambda_reliability * self._reliability_term(
                branch_reliability, branch_predictions, target, mask)
        return loss

    @torch.no_grad()
    def components(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        pde_prediction: torch.Tensor | None = None,
        init_prediction: torch.Tensor | None = None,
    ) -> dict[str, float]:
        zero = prediction.sum() * 0.0
        final_loss = self._masked_smooth_l1(prediction, target, mask)
        prior_loss = zero if pde_prediction is None else self._masked_smooth_l1(pde_prediction, target, mask)
        init_loss = zero if init_prediction is None else self._masked_smooth_l1(init_prediction, target, mask)
        total = final_loss + self.lambda_prior * prior_loss + self.lambda_init * init_loss
        return {
            "loss": float(total.item()),
            "final": float(final_loss.item()),
            "prior": float(prior_loss.item()),
            "init": float(init_loss.item()),
            "weighted_prior": float((self.lambda_prior * prior_loss).item()),
            "weighted_init": float((self.lambda_init * init_loss).item()),
        }
