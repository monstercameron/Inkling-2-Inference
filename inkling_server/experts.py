"""Single-token expert dispatch for CUDA decoding."""

import types

import torch
import torch.nn.functional as F
from .compact_experts import decode_compact_experts
from .expert_kernels import decode_experts
from .quantization import dequantize_device


def install_decode_dispatch(model):
    """Use batched GPU operations during decoding; retain grouped prefill dispatch."""
    for layer in model.model.layers:
        experts = layer.mlp.experts
        original_forward = experts.forward

        def forward(self, hidden_states, top_k_index, top_k_weights, original=original_forward):
            if self.gate_up_proj.dtype == torch.uint8:
                if hidden_states.shape[0] == 1:
                    return decode_compact_experts(hidden_states, top_k_index[0], top_k_weights[0],
                                                  self.gate_up_proj, self.down_proj,
                                                  self.intermediate_dim, self.down_proj_kind)
                result = torch.zeros_like(hidden_states, dtype=torch.float32)
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                for expert in expert_hit:
                    expert_index = int(expert[0].item())
                    if expert_index == self.num_experts:
                        continue
                    slots, tokens = torch.where(expert_mask[expert_index])
                    gate_up = dequantize_device(self.gate_up_proj[expert_index], self.gate_up_proj_kind)
                    gate_up = gate_up.reshape(2 * self.intermediate_dim, self.hidden_dim)
                    activation = self._apply_gate(F.linear(hidden_states[tokens], gate_up))
                    down = dequantize_device(self.down_proj[expert_index], self.down_proj_kind)
                    down = down.reshape(self.hidden_dim, self.intermediate_dim)
                    output = F.linear(activation, down) * top_k_weights[tokens, slots, None]
                    result.index_add_(0, tokens, output.float())
                return result.to(hidden_states.dtype)
            if hidden_states.shape[0] != 1:
                return original(hidden_states, top_k_index, top_k_weights)
            return decode_experts(hidden_states, top_k_index[0], top_k_weights[0], self.gate_up_proj, self.down_proj)

        experts.forward = types.MethodType(forward, experts)
