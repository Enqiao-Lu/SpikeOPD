from __future__ import annotations

import torch
from spikingjelly.activation_based import functional
from torch import nn

from .bispik_block import BiSpikBlock
from .bispik_config import BiSpikConfig


class BiSpikModel(nn.Module):
    def __init__(self, config: BiSpikConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layers = nn.ModuleList(
            BiSpikBlock.from_config(config) for _ in range(config.num_hidden_layers)
        )
        self.token_embedding.weight.data.normal_(mean=0.0, std=config.initializer_range)
        self.position_embeddings.weight.data.normal_(mean=0.0, std=config.initializer_range)
        if self.token_embedding.padding_idx is not None:
            self.token_embedding.weight.data[self.token_embedding.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        return_spike_stats: bool = False,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...] | list[dict[str, torch.Tensor]] | None]:
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must be an integer tensor")
        functional.reset_net(self)

        sequence_length = input_ids.shape[-1]
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        base_embedding = self.token_embedding(input_ids) + self.position_embeddings(positions)
        input_scale = self.config.input_scale
        if input_scale is None:
            input_scale = 1.0 / max(self.config.initializer_range, 1e-6)
        base_embedding = base_embedding * input_scale
        if attention_mask is not None:
            base_embedding = base_embedding * attention_mask.unsqueeze(-1).to(base_embedding.dtype)

        embeddings = []
        last_hidden_states = []
        hidden_by_layer = [[] for _ in self.layers]
        attention_by_layer = [[] for _ in self.layers]
        rates_by_step = []

        for step in range(self.config.num_steps):
            hidden = base_embedding * ((step + 1) / self.config.num_steps)
            embeddings.append(hidden)
            step_rates = []
            for index, layer in enumerate(self.layers):
                result = layer(
                    hidden,
                    attention_mask=attention_mask,
                    return_attention=output_attentions,
                    return_spike_stats=return_spike_stats,
                )
                if output_attentions or return_spike_stats:
                    hidden, attention, rates = result
                    if output_attentions:
                        attention_by_layer[index].append(attention)
                    if return_spike_stats:
                        step_rates.append(rates)
                else:
                    hidden = result
                if attention_mask is not None:
                    hidden = hidden * attention_mask.unsqueeze(-1).to(hidden.dtype)
                if output_hidden_states:
                    hidden_by_layer[index].append(hidden)
            last_hidden_states.append(hidden)
            if return_spike_stats:
                rates_by_step.append(step_rates)

        embedding_states = torch.stack(embeddings)
        return {
            "last_hidden_state": torch.stack(last_hidden_states).mean(dim=0),
            "embedding_states": embedding_states,
            "hidden_states": (embedding_states, *(torch.stack(layer) for layer in hidden_by_layer))
            if output_hidden_states
            else None,
            "attentions": tuple(torch.stack(layer) for layer in attention_by_layer)
            if output_attentions
            else None,
            "spike_stats_by_step": rates_by_step if return_spike_stats else None,
            "spike_stats": rates_by_step[-1] if return_spike_stats else None,
        }
