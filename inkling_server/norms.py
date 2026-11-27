"""Fused RMS normalization for the model's CUDA inference path."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopRMSNorm, Inkling2LoopUnweightedRMSNorm,
)


@triton.jit
def _rms_norm(x, weight, output, N: tl.constexpr, EPS: tl.constexpr, WEIGHTED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(x + row * N + col, col < N, 0).to(tl.float32)
    variance = tl.sum(value * value, axis=0) / N
    normalized = value * tl.rsqrt(variance + EPS)
    if WEIGHTED:
        normalized *= tl.load(weight + col, col < N, 1).to(tl.float32)
    tl.store(output + row * N + col, normalized, col < N)


def rms_norm(x, weight, eps, out_dtype=None):
    source = x.contiguous()
    output = torch.empty(source.shape, device=source.device, dtype=out_dtype or source.dtype)
    width = source.shape[-1]
    rows = source.numel() // width
    _rms_norm[(rows,)](source, weight if weight is not None else source, output,
                       width, eps, weight is not None, triton.next_power_of_2(width))
    return output


def install_fused_norms(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopRMSNorm):
            def forward(self, hidden_states, out_dtype=None):
                return rms_norm(hidden_states, self.weight, self.variance_epsilon, out_dtype=out_dtype)
            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopUnweightedRMSNorm):
            def forward(self, hidden_states, out_dtype=None):
                return rms_norm(hidden_states, None, self.eps, out_dtype=out_dtype)
            module.forward = types.MethodType(forward, module)
