from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

SPIKE_LAYERS = (3, 6, 9, 12)  # One-based decoder layer numbers in Eq. (9).


@dataclass(slots=True)
class SpikeOPDConfig:
    reference_weight: float = 0.75
    spike_weight: float = 0.30
    spike_reference_rho: float = 1.0
    spike_rate_min: float = 0.01
    spike_rate_max: float = 0.58

    def __post_init__(self) -> None:
        if min(self.reference_weight, self.spike_weight, self.spike_reference_rho) < 0:
            raise ValueError("SpikeOPD loss weights must be non-negative")
        if not 0 <= self.spike_rate_min < self.spike_rate_max <= 1:
            raise ValueError("spike-rate interval must satisfy 0 <= min < max <= 1")


def response_prediction_mask(response_mask: Tensor, *, sequence_length: int) -> Tensor:
    if response_mask.ndim != 2 or response_mask.size(1) != sequence_length:
        raise ValueError("response_mask must match the token sequence")
    mask = response_mask[:, 1:].bool()
    if not mask.any():
        raise ValueError("a trajectory must contain at least one response token")
    return mask


def _full_kl(source_logits: Tensor, target_logits: Tensor, prediction_mask: Tensor) -> Tensor:
    if source_logits.ndim != 3 or source_logits.shape != target_logits.shape:
        raise ValueError("both policies must supply identical [batch, position, vocabulary] shapes")
    if prediction_mask.shape != source_logits.shape[:2]:
        raise ValueError("prediction_mask must match the batch and position dimensions")
    mask = prediction_mask.to(device=source_logits.device, dtype=torch.bool)
    if not mask.any():
        raise ValueError("prediction_mask must select at least one position")
    log_p = source_logits[mask].float().log_softmax(dim=-1)
    log_q = target_logits[mask].float().log_softmax(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()


def full_forward_kl(
    *, teacher_logits: Tensor, student_logits: Tensor, prediction_mask: Tensor
) -> Tensor:
    return _full_kl(teacher_logits.detach(), student_logits, prediction_mask)


def reference_policy_kl(
    *, student_logits: Tensor, reference_logits: Tensor, prediction_mask: Tensor
) -> Tensor:
    return _full_kl(student_logits, reference_logits.detach(), prediction_mask)


def layer_firing_rates(
    spike_stats_by_step: Sequence[Sequence[Mapping[str, Tensor]]],
    prediction_mask: Tensor,
) -> Tensor:
    """Average each selected layer over simulation steps and response-predicting positions."""
    if len(spike_stats_by_step) != 4:
        raise ValueError("SpikeOPD requires four simulation steps")
    rates = []
    for step in spike_stats_by_step:
        if len(step) < max(SPIKE_LAYERS):
            raise ValueError(f"SpikeOPD requires decoder layers {SPIKE_LAYERS}")
        layer_rates = []
        for layer in SPIKE_LAYERS:
            by_position = step[layer - 1]["spike_rate_by_position"]
            layer_rates.append(by_position[:, :-1][prediction_mask].float().mean())
        rates.append(torch.stack(layer_rates))
    return torch.stack(rates).mean(dim=0)


def compute_spikeopd_loss(
    *,
    student_outputs: Mapping,
    teacher_outputs: Mapping,
    reference_outputs: Mapping,
    response_mask: Tensor,
    config: SpikeOPDConfig | None = None,
) -> dict[str, Tensor]:
    settings = config or SpikeOPDConfig()
    student = student_outputs["logits"]
    teacher = teacher_outputs["logits"]
    reference = reference_outputs["logits"]
    if student.shape != teacher.shape or student.shape != reference.shape:
        raise ValueError("all three policies must score the same prefixes and vocabulary")

    mask = response_prediction_mask(response_mask, sequence_length=student.size(1)).to(student.device)
    opd_loss = full_forward_kl(
        teacher_logits=teacher[:, :-1],
        student_logits=student[:, :-1],
        prediction_mask=mask,
    )
    reference_loss = reference_policy_kl(
        student_logits=student[:, :-1],
        reference_logits=reference[:, :-1],
        prediction_mask=mask,
    )

    student_rates = layer_firing_rates(student_outputs["spike_stats_by_step"], mask)
    reference_rates = layer_firing_rates(reference_outputs["spike_stats_by_step"], mask).detach()
    below = F.relu(settings.spike_rate_min - student_rates).square()
    above = F.relu(student_rates - settings.spike_rate_max).square()
    drift = (student_rates - reference_rates).square()
    spike_loss = (below + above + settings.spike_reference_rho * drift).mean()

    return {
        "total_loss": opd_loss
        + settings.reference_weight * reference_loss
        + settings.spike_weight * spike_loss,
        "opd_loss": opd_loss,
        "reference_loss": reference_loss,
        "spike_loss": spike_loss,
        "student_layer_rates": student_rates,
        "reference_layer_rates": reference_rates,
    }
