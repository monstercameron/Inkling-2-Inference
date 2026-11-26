"""Fused per-head scaling and L2 clipping."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip, Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip,
)


@triton.jit
def _clip(x, scale, positions, out, D: tl.constexpr, HEADS: tl.constexpr,
          THRESHOLD: tl.constexpr, WEIGHTED: tl.constexpr, LOG: tl.constexpr,
          ALPHA: tl.constexpr, FLOOR: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(x + row * D + col, col < D, 0).to(tl.float32)
    if WEIGHTED:
        value *= tl.load(scale + (row % HEADS) * D + col, col < D, 1).to(tl.float32)
    norm = tl.sqrt(tl.sum(value * value, axis=0))
    value *= tl.minimum(THRESHOLD / (norm + 1.0e-6), 1.0)
    if LOG:
        # The reference rounds to the input dtype before applying position scaling.
        value = value.to(out.dtype.element_ty).to(tl.float32)
        position = tl.load(positions + row // HEADS).to(tl.float32)
        value *= 1.0 + ALPHA * tl.log(tl.maximum((position + 1.0) / FLOOR, 1.0))
    tl.store(out + row * D + col, value, col < D)


def clip(x, threshold, weight=None, positions=None, alpha=0.0, floor=1):
    source = x.contiguous()
    output = torch.empty_like(source)
    width = source.shape[-1]
    heads = source.shape[-2]
    rows = source.numel() // width
    _clip[(rows,)](source, weight if weight is not None else source,
                   positions if positions is not None else source, output, width, heads, threshold,
                   weight is not None, positions is not None, alpha, floor, triton.next_power_of_2(width))
    return output


def install_clipping(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopLogScaledL2Clip):
            def forward(self, hidden_states, position_ids):
                return clip(hidden_states, self.l2_clip.threshold, self.scale, position_ids,
                            self.log_scale.log_scaling_alpha, self.log_scale.log_scaling_n_floor)
            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopScaledL2Clip):
            def forward(self, hidden_states, position_ids=None):
                return clip(hidden_states, self.threshold, self.scale)
            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopL2Clip):
            def forward(self, hidden_states):
                return clip(hidden_states, self.threshold)
            module.forward = types.MethodType(forward, module)
