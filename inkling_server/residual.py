"""Fused attention residuals for one-token decoding."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual, Inkling2LoopMessageAttentionResidual,
)


@triton.jit
def _residual(blocks, partial, queries, output, H: tl.constexpr, COUNT: tl.constexpr,
              ROWS: tl.constexpr, COLS: tl.constexpr):
    q = tl.program_id(0)
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    block_values = tl.load(blocks + rows[:, None] * H + cols[None, :],
                           (rows[:, None] < COUNT) & (cols[None, :] < H), 0).to(tl.float32)
    partial_values = tl.load(partial + cols, cols < H, 0).to(tl.float32)
    values = tl.where(rows[:, None] == COUNT, partial_values[None, :], block_values)
    inv_rms = tl.rsqrt(tl.sum(values * values, axis=1) / H + 1.0e-6)
    normalized = values * inv_rms[:, None]
    query = tl.load(queries + q * H + cols, cols < H, 0).to(tl.float32)
    score = tl.sum(normalized * query[None, :], axis=1) * tl.rsqrt(tl.full((), H, tl.float32))
    score = tl.where(rows <= COUNT, score, -float('inf'))
    probability = tl.exp(score - tl.max(score, axis=0))
    probability /= tl.sum(probability, axis=0)
    result = tl.sum(normalized * probability[:, None], axis=0)
    tl.store(output + q * H + cols, result, cols < H)


def attention_residual(block_states, partial, queries):
    blocks = block_states.contiguous()
    partial = partial.contiguous()
    queries = queries.contiguous().reshape(-1, partial.shape[-1])
    count = blocks.shape[-2]
    hidden = partial.shape[-1]
    result = torch.empty((queries.shape[0], hidden), device=partial.device, dtype=torch.float32)
    _residual[(queries.shape[0],)](blocks, partial, queries, result, hidden, count,
                                   triton.next_power_of_2(count + 1), triton.next_power_of_2(hidden))
    return result.reshape(1, 1, queries.shape[0], hidden)


def install_attention_residuals(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopBlockAttentionResidual):
            original = module.forward

            def forward(self, block_states, partial_block_states, original=original):
                if partial_block_states.shape[:2] == (1, 1):
                    return attention_residual(block_states, partial_block_states, self.query).unbind(-2)
                return original(block_states, partial_block_states)

            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopMessageAttentionResidual):
            original = module.forward

            def forward(self, block_states, partial_block_states, loop_layer_idx, original=original):
                if partial_block_states.shape[:2] == (1, 1):
                    return attention_residual(block_states, partial_block_states, self.query[loop_layer_idx])
                return original(block_states, partial_block_states, loop_layer_idx)

            module.forward = types.MethodType(forward, module)
