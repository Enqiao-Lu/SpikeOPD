from __future__ import annotations

import torch
from torch import nn

from .bispik_config import BiSpikConfig
from .paper_lif import PaperLIFNode


class BiSpikMLP(nn.Module):
    def __init__(self, config: BiSpikConfig) -> None:
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.lif = PaperLIFNode(
            alpha=config.membrane_decay,
            v_threshold=config.spike_threshold,
            surrogate_alpha=config.surrogate_alpha,
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.lif(self.fc1(hidden_state)))
