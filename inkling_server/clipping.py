"""Fused per-head scaling and L2 clipping (supports strided slices from fused QKV projections with zero copy)."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip, Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip,
)


@triton.jit
def _clip_strided(
    x_ptr, scale_ptr, pos_ptr, out_ptr,
    x_stride_t, x_stride_h,
    out_stride_t, out_stride_h,
    D: tl.constexpr, HEADS: tl.constexpr,
    THRESHOLD: tl.constexpr, WEIGHTED: tl.constexpr, LOG: tl.constexpr,
    ALPHA: tl.constexpr, FLOOR: tl.constexpr, BLOCK: tl.constexpr,
):
    """Process one (token, head) vector directly from strided input (e.g., fused Q/Gate/Rel/Sink split)."""
    row = tl.program_id(0).to(tl.int64)
    tok = row // HEADS
    head = row % HEADS
    col = tl.arange(0, BLOCK)
    mask = col < D
    value = tl.load(x_ptr + tok * x_stride_t + head * x_stride_h + col, mask, 0.0).to(tl.float32)
    if WEIGHTED:
        value *= tl.load(scale_ptr + head * D + col, mask, 1.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(value * value, axis=0))
    value *= tl.minimum(THRESHOLD / (norm + 1.0e-6), 1.0)
    if LOG:
        # The reference rounds to the input dtype before applying position scaling.
        value = value.to(out_ptr.dtype.element_ty).to(tl.float32)
        position = tl.load(pos_ptr + tok).to(tl.float32)
        value *= 1.0 + ALPHA * tl.log(tl.maximum((position + 1.0) / FLOOR, 1.0))
    tl.store(out_ptr + tok * out_stride_t + head * out_stride_h + col, value, mask)


def clip(x, threshold, weight=None, positions=None, alpha=0.0, floor=1, transpose_output: bool = False):
    """Apply optional per-head scale, L2 clip, and log position scale.

    Accepts strided [B, T, H, D] inputs with stride(-1) == 1 without calling .contiguous().
    When transpose_output=True and x.ndim == 4 and x.shape[0] == 1, writes directly in [1, H, T, D]
    contiguous layout so the caller avoids both input copy and output transpose copy!
    """
    if x.stride(-1) != 1 or (x.ndim == 4 and x.shape[0] != 1):
        x = x.contiguous()
    width = x.shape[-1]
    heads = x.shape[-2]
    if x.ndim == 4 and x.shape[0] == 1:
        tokens = x.shape[1]
        x_st, x_sh = x.stride(1), x.stride(2)
        if transpose_output:
            output = torch.empty((1, heads, tokens, width), device=x.device, dtype=x.dtype)
            out_st, out_sh = output.stride(2), output.stride(1)
        else:
            output = torch.empty((1, tokens, heads, width), device=x.device, dtype=x.dtype)
            out_st, out_sh = output.stride(1), output.stride(2)
        rows = tokens * heads
    else:
        x = x.contiguous()
        output = torch.empty_like(x)
        x_st, x_sh = heads * width, width
        out_st, out_sh = heads * width, width
        rows = x.numel() // width

    _clip_strided[(rows,)](
        x, weight if weight is not None else x,
        positions if positions is not None else x, output,
        x_st, x_sh, out_st, out_sh,
        width, heads, threshold,
        weight is not None, positions is not None, alpha, floor,
        triton.next_power_of_2(width),
    )
    return output


def install_clipping(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopLogScaledL2Clip):
            def forward(self, hidden_states, position_ids, transpose_output=False):
                return clip(hidden_states, self.l2_clip.threshold, self.scale, position_ids,
                            self.log_scale.log_scaling_alpha, self.log_scale.log_scaling_n_floor,
                            transpose_output=transpose_output)
            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopScaledL2Clip):
            def forward(self, hidden_states, position_ids=None, transpose_output=False):
                return clip(hidden_states, self.threshold, self.scale, transpose_output=transpose_output)
            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopL2Clip):
            def forward(self, hidden_states, transpose_output=False):
                return clip(hidden_states, self.threshold, transpose_output=transpose_output)
            module.forward = types.MethodType(forward, module)
