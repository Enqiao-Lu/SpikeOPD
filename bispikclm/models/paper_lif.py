from __future__ import annotations

import torch
from spikingjelly.activation_based import base, surrogate


class PaperLIFNode(base.MemoryModule):
    """LIF state transition used by Eq. (4) of the SpikeOPD paper."""

    def __init__(
        self,
        *,
        alpha: float,
        v_threshold: float,
        surrogate_alpha: float,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        if v_threshold <= 0.0:
            raise ValueError("v_threshold must be positive")
        self.alpha = float(alpha)
        self.v_threshold = float(v_threshold)
        self.v_reset = None
        self.surrogate_function = surrogate.ATan(alpha=surrogate_alpha)
        self.register_memory("v", 0.0)
        self.register_memory("previous_spike", 0.0)

    def single_step_forward(self, current: torch.Tensor) -> torch.Tensor:
        if not isinstance(self.v, torch.Tensor):
            self.v = torch.zeros_like(current)
        if not isinstance(self.previous_spike, torch.Tensor):
            self.previous_spike = torch.zeros_like(current)
        self.v = self.alpha * self.v + current - self.v_threshold * self.previous_spike
        spike = self.surrogate_function(self.v - self.v_threshold)
        self.previous_spike = spike
        return spike

    def extra_repr(self) -> str:
        return f"alpha={self.alpha}, v_threshold={self.v_threshold}, v_reset=None"
