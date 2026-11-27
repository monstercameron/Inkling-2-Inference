"""Native Blackwell NVFP4 and MXFP8 hardware quantized expert execution."""

import types

import torch
import torch.nn.functional as F

from .quantization import (
    decode_mxfp8_experts_fused,
    decode_nvfp4_experts_fused,
    mxfp8_scaled_mm,
    nvfp4_scaled_mm,
    prefill_mxfp8_experts_grouped,
    prefill_nvfp4_experts_grouped,
    quantize_mxfp8_activations,
    quantize_nvfp4_activations,
)


def _forward_nvfp4(self, hidden_states, top_k_index, top_k_weights):
    num_tokens = hidden_states.shape[0]
    if num_tokens < 16 and self.hidden_dim % 256 == 0 and self.intermediate_dim % 128 == 0:
        return decode_nvfp4_experts_fused(
            hidden_states, top_k_index, top_k_weights,
            self.w13_weight, self.w13_scale, self.w13_factor,
            self.w2_weight, self.w2_scale, self.w2_factor,
            self.intermediate_dim,
        )
    if num_tokens >= 16 and self.hidden_dim % 128 == 0 and self.intermediate_dim % 128 == 0:
        return prefill_nvfp4_experts_grouped(
            hidden_states, top_k_index, top_k_weights,
            self.w13_weight, self.w13_scale, self.w13_factor,
            self.w2_weight, self.w2_scale, self.w2_factor,
            self.intermediate_dim, self.num_experts,
        )

    result = torch.zeros_like(hidden_states, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
    for expert_idx in expert_hit:
        if expert_idx == self.num_experts:
            continue
        slots, tokens = torch.where(expert_mask[expert_idx])
        x_q, x_s, x_global = quantize_nvfp4_activations(hidden_states[tokens])
        gate_up = nvfp4_scaled_mm(
            x_q, x_s, x_global,
            self.w13_weight[expert_idx], self.w13_scale[expert_idx], self.w13_factor[expert_idx],
            output_dtype=hidden_states.dtype,
        )
        activation = self._apply_gate(gate_up)
        act_q, act_s, act_global = quantize_nvfp4_activations(activation)
        out = nvfp4_scaled_mm(
            act_q, act_s, act_global,
            self.w2_weight[expert_idx], self.w2_scale[expert_idx], self.w2_factor[expert_idx],
            output_dtype=torch.float32,
        )
        result.index_add_(0, tokens, out * top_k_weights[tokens, slots, None].float())
    return result.to(hidden_states.dtype)


def _forward_mxfp8(self, hidden_states, top_k_index, top_k_weights):
    num_tokens = hidden_states.shape[0]
    if num_tokens < 16 and self.hidden_dim % 256 == 0 and self.intermediate_dim % 128 == 0:
        return decode_mxfp8_experts_fused(
            hidden_states, top_k_index, top_k_weights,
            self.w13_weight, self.w13_scale,
            self.w2_weight, self.w2_scale,
            self.intermediate_dim,
        )
    if num_tokens >= 16 and self.hidden_dim % 128 == 0 and self.intermediate_dim % 128 == 0:
        return prefill_mxfp8_experts_grouped(
            hidden_states, top_k_index, top_k_weights,
            self.w13_weight, self.w13_scale,
            self.w2_weight, self.w2_scale,
            self.intermediate_dim, self.num_experts,
        )

    result = torch.zeros_like(hidden_states, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
    for expert_idx in expert_hit:
        if expert_idx == self.num_experts:
            continue
        slots, tokens = torch.where(expert_mask[expert_idx])
        x_q, x_s = quantize_mxfp8_activations(hidden_states[tokens])
        gate_up = mxfp8_scaled_mm(
            x_q, x_s,
            self.w13_weight[expert_idx], self.w13_scale[expert_idx],
            output_dtype=hidden_states.dtype,
        )
        activation = self._apply_gate(gate_up)
        act_q, act_s = quantize_mxfp8_activations(activation)
        out = mxfp8_scaled_mm(
            act_q, act_s,
            self.w2_weight[expert_idx], self.w2_scale[expert_idx],
            output_dtype=torch.float32,
        )
        result.index_add_(0, tokens, out * top_k_weights[tokens, slots, None].float())
    return result.to(hidden_states.dtype)


def install_quantized_experts(model):
    """Attach native NVFP4/MXFP8 quantized execution to MoE expert modules."""
    for layer in model.model.layers:
        experts = layer.mlp.experts
        kind = getattr(experts, "quant_format", None)
        if kind == "nvfp4":
            experts.forward = types.MethodType(_forward_nvfp4, experts)
        elif kind == "mxfp8":
            experts.forward = types.MethodType(_forward_mxfp8, experts)
