"""Fused block/message attention residuals for decode and prefill."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual, Inkling2LoopMessageAttentionResidual,
)


@triton.jit
def _residual(blocks, partial, queries, output,
              blocks_stride_t, blocks_stride_c, partial_stride_t,
              H: tl.constexpr, COUNT: tl.constexpr, NQ: tl.constexpr,
              ROWS: tl.constexpr, QS: tl.constexpr, BLOCK_H: tl.constexpr):
    """One token per program: attention over [block_states..., partial] with NQ learned queries.

    Matches the reference: unweighted RMS norm (eps 1e-6) of every stacked state, scores scaled by
    H**-0.5, FP32 softmax and an FP32 weighted sum of the normalized states. The hidden dimension is
    processed in BLOCK_H column tiles (two passes) so register use stays bounded for any block count.
    """
    t = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, ROWS)
    qs = tl.arange(0, QS)
    row_ok = rows <= COUNT
    q_ok = qs < NQ
    block_base = blocks + t * blocks_stride_t
    partial_base = partial + t * partial_stride_t

    sumsq = tl.zeros((ROWS,), dtype=tl.float32)
    dots = tl.zeros((ROWS, QS), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        col_ok = cols < H
        bv = tl.load(block_base + rows[:, None] * blocks_stride_c + cols[None, :],
                     (rows[:, None] < COUNT) & col_ok[None, :], 0).to(tl.float32)
        pv = tl.load(partial_base + cols, col_ok, 0).to(tl.float32)
        values = tl.where(rows[:, None] == COUNT, pv[None, :], bv)
        qv = tl.load(queries + qs[:, None] * H + cols[None, :], q_ok[:, None] & col_ok[None, :], 0).to(tl.float32)
        sumsq += tl.sum(values * values, axis=1)
        dots += tl.sum(values[:, None, :] * qv[None, :, :], axis=2)

    inv_rms = tl.rsqrt(sumsq / H + 1.0e-6)
    score = dots * inv_rms[:, None] * tl.rsqrt(tl.full((), H, tl.float32))
    score = tl.where(row_ok[:, None], score, -float("inf"))
    probability = tl.exp(score - tl.max(score, axis=0)[None, :])
    probability /= tl.sum(probability, axis=0)[None, :]
    coef = probability * inv_rms[:, None]

    out_base = output + t * NQ * H
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        col_ok = cols < H
        bv = tl.load(block_base + rows[:, None] * blocks_stride_c + cols[None, :],
                     (rows[:, None] < COUNT) & col_ok[None, :], 0).to(tl.float32)
        pv = tl.load(partial_base + cols, col_ok, 0).to(tl.float32)
        values = tl.where(rows[:, None] == COUNT, pv[None, :], bv)
        result = tl.sum(coef[:, :, None] * values[:, None, :], axis=0)
        tl.store(out_base + qs[:, None] * H + cols[None, :], result, q_ok[:, None] & col_ok[None, :])


def attention_residual(block_states, partial, queries):
    """block_states [B, T, C, H], partial [B, T, H], queries [NQ, H] -> FP32 [B, T, NQ, H]."""
    hidden = partial.shape[-1]
    lead = partial.shape[:-1]
    count = block_states.shape[-2]
    partial = partial.reshape(-1, hidden)
    if partial.stride(-1) != 1:
        partial = partial.contiguous()
    blocks = block_states.reshape(partial.shape[0], count, hidden) if count else None
    if count and blocks.stride(-1) != 1:
        blocks = blocks.contiguous()
    queries = queries.reshape(-1, hidden).contiguous()
    tokens, nq = partial.shape[0], queries.shape[0]
    result = torch.empty((tokens, nq, hidden), device=partial.device, dtype=torch.float32)
    rows = triton.next_power_of_2(count + 1)
    qs = triton.next_power_of_2(nq)
    block_h = max(32, min(256, 4096 // (rows * qs)))
    _residual[(tokens,)](
        blocks if count else partial, partial, queries, result,
        blocks.stride(0) if count else 0, blocks.stride(1) if count else 0, partial.stride(0),
        hidden, count, nq, rows, qs, block_h, num_warps=4,
    )
    return result.reshape(*lead, nq, hidden)


def install_attention_residuals(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopBlockAttentionResidual):
            def forward(self, block_states, partial_block_states):
                return attention_residual(block_states, partial_block_states, self.query).unbind(-2)

            module.forward = types.MethodType(forward, module)
        elif isinstance(module, Inkling2LoopMessageAttentionResidual):
            def forward(self, block_states, partial_block_states, loop_layer_idx):
                return attention_residual(block_states, partial_block_states, self.query[loop_layer_idx])

            module.forward = types.MethodType(forward, module)
