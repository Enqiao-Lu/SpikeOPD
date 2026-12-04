from __future__ import annotations

import math

import torch
from torch import nn

from .bispik_config import BiSpikConfig
from .paper_lif import PaperLIFNode


class BiSpikAttention(nn.Module):
    def __init__(self, config: BiSpikConfig) -> None:
        super().__init__()
        self.config = config
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        lif_kwargs = {
            "alpha": config.membrane_decay,
            "v_threshold": config.spike_threshold,
            "surrogate_alpha": config.surrogate_alpha,
        }
        self.q_lif = PaperLIFNode(**lif_kwargs)
        self.k_lif = PaperLIFNode(**lif_kwargs)
        self.v_lif = PaperLIFNode(**lif_kwargs)
        self.attn_lif = PaperLIFNode(**lif_kwargs)
        self.attn_out_lif = PaperLIFNode(**lif_kwargs)
        self.out_lif = PaperLIFNode(**lif_kwargs)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, sequence_length, _ = tensor.shape
        return (
            tensor.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.config.hidden_size)
        )

    def forward(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        query = self._split_heads(self.q_proj(hidden_state))
        key = self._split_heads(self.k_proj(hidden_state))
        value = self._split_heads(self.v_proj(hidden_state))
        query_spikes = self.q_lif(query)
        key_spikes = self.k_lif(key)
        value_spikes = self.v_lif(value)
        attention_int = torch.matmul(query_spikes, key_spikes.transpose(-1, -2))
        attention_scores = attention_int / math.sqrt(self.head_dim)
        sequence_length = hidden_state.shape[-2]
        causal_mask = torch.ones(
            (sequence_length, sequence_length),
            dtype=attention_scores.dtype,
            device=hidden_state.device,
        ).tril()
        valid_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        if attention_mask is not None:
            key_mask = attention_mask[:, None, None, :].to(
                dtype=attention_scores.dtype,
                device=hidden_state.device,
            )
            valid_mask = valid_mask * key_mask

        masked_attention_scores = attention_scores * valid_mask
        attention_spikes = self.attn_lif(masked_attention_scores) * valid_mask
        attention_out = torch.matmul(attention_spikes, value_spikes)
        attention_out_spikes = self.attn_out_lif(attention_out)
        projected = self.out_proj(self._merge_heads(attention_out_spikes))
        attended = self.out_lif(projected)
        return {
            "context": attended,
            "attention_scores": masked_attention_scores,
            "attention_int": attention_int,
            "query_spikes": query_spikes,
            "key_spikes": key_spikes,
            "value_spikes": value_spikes,
            "attention_spikes": attention_spikes,
        }
