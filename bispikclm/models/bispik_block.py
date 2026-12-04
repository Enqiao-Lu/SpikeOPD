from __future__ import annotations

import torch
from torch import nn

from .bispik_attention import BiSpikAttention
from .bispik_config import BiSpikConfig
from .bispik_mlp import BiSpikMLP
from .paper_lif import PaperLIFNode


class BiSpikBlock(nn.Module):
    def __init__(
        self, attention: BiSpikAttention, mlp: BiSpikMLP, config: BiSpikConfig | None = None
    ) -> None:
        super().__init__()
        self.attention = attention
        self.mlp = mlp
        self.config = config or attention.config
        self.spike_threshold = self.config.spike_threshold
        self.membrane_decay = self.config.membrane_decay
        self.attention_norm = nn.LayerNorm(self.config.hidden_size)
        self.mlp_norm = nn.LayerNorm(self.config.hidden_size)
        self.out_lif = PaperLIFNode(
            alpha=self.config.membrane_decay,
            v_threshold=self.config.spike_threshold,
            surrogate_alpha=self.config.surrogate_alpha,
        )

    @classmethod
    def from_config(cls, config: BiSpikConfig) -> "BiSpikBlock":
        return cls(attention=BiSpikAttention(config), mlp=BiSpikMLP(config), config=config)

    def forward(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_attention: bool = False,
        return_spike_stats: bool = False,
    ):
        attended = self.attention(self.attention_norm(hidden_state), attention_mask=attention_mask)
        residual = hidden_state + attended["context"]
        spikes = self.out_lif(residual + self.mlp(self.mlp_norm(residual)))
        if return_attention or return_spike_stats:
            stats = {"spike_rate_by_position": spikes.mean(dim=-1)} if return_spike_stats else None
            return spikes, attended["attention_spikes"], stats
        return spikes
