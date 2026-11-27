"""Fused block/message attention residuals for decode and prefill."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual, Inkling2LoopMessageAttentionResidual,
)


@triton.jit
def _residual_decode_p1(
    blocks, partial, queries, part_sumsq, part_dots,
    blocks_stride_c,
    H: tl.constexpr, COUNT: tl.constexpr, NQ: tl.constexpr,
    ROWS: tl.constexpr, QS: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """Single-token parallel H-split pass 1: distributes H across CTAs so all SMs participate during decode."""
    tile = tl.program_id(0)
    cols = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    col_ok = cols < H
    rows = tl.arange(0, ROWS)

    bv = tl.load(blocks + rows[:, None] * blocks_stride_c + cols[None, :],
                 (rows[:, None] < COUNT) & col_ok[None, :], 0.0).to(tl.float32)
    pv = tl.load(partial + cols, col_ok, 0.0).to(tl.float32)
    values = tl.where(rows[:, None] == COUNT, pv[None, :], bv)

    sumsq = tl.sum(values * values, axis=1)
    tl.store(part_sumsq + tile * ROWS + rows, sumsq)

    for q in tl.static_range(QS):
        if q < NQ:
            qv = tl.load(queries + q * H + cols, col_ok, 0.0).to(tl.float32)
            dot_q = tl.sum(values * qv[None, :], axis=1)
            tl.store(part_dots + (tile * QS + q) * ROWS + rows, dot_q)


@triton.jit
def _residual_decode_p2(
    blocks, partial, part_sumsq, part_dots, output,
    blocks_stride_c,
    H: tl.constexpr, COUNT: tl.constexpr, NQ: tl.constexpr,
    ROWS: tl.constexpr, QS: tl.constexpr, BLOCK_H: tl.constexpr,
    NUM_TILES: tl.constexpr, TILES_PAD: tl.constexpr,
):
    """Single-token parallel H-split pass 2: reduce partial stats, softmax, and write weighted output slice."""
    tile = tl.program_id(0)
    cols = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    col_ok = cols < H
    rows = tl.arange(0, ROWS)
    row_ok = rows <= COUNT
    ts = tl.arange(0, TILES_PAD)
    t_ok = ts < NUM_TILES

    sumsq_tiles = tl.load(part_sumsq + ts[:, None] * ROWS + rows[None, :], t_ok[:, None], 0.0)
    sumsq = tl.sum(sumsq_tiles, axis=0)
    inv_rms = tl.rsqrt(sumsq / H + 1.0e-6)
    scale = inv_rms * tl.rsqrt(tl.full((), H, tl.float32))

    bv = tl.load(blocks + rows[:, None] * blocks_stride_c + cols[None, :],
                 (rows[:, None] < COUNT) & col_ok[None, :], 0.0).to(tl.float32)
    pv = tl.load(partial + cols, col_ok, 0.0).to(tl.float32)
    values = tl.where(rows[:, None] == COUNT, pv[None, :], bv)

    for q in tl.static_range(QS):
        if q < NQ:
            dot_tiles = tl.load(part_dots + (ts[:, None] * QS + q) * ROWS + rows[None, :], t_ok[:, None], 0.0)
            dots = tl.sum(dot_tiles, axis=0)
            score = tl.where(row_ok, dots * scale, -float("inf"))
            prob = tl.exp(score - tl.max(score, axis=0))
            prob /= tl.sum(prob, axis=0)
            coef = prob * inv_rms
            res = tl.sum(coef[:, None] * values, axis=0)
            tl.store(output + q * H + cols, res, col_ok)


@triton.jit
def _residual(blocks, partial, queries, output,
              blocks_stride_t, blocks_stride_c, partial_stride_t,
              H: tl.constexpr, COUNT: tl.constexpr, NQ: tl.constexpr,
              ROWS: tl.constexpr, QS: tl.constexpr, BLOCK_H: tl.constexpr):
    """One token per program: attention over [block_states..., partial] with NQ learned queries.

    Uses a static loop over queries (1..4) instead of a 3D (ROWS, QS, BLOCK_H) tensor so BLOCK_H stays large
    without spilling registers even for multi-query full-attention and message-attention residuals.
    """
    t = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, ROWS)
    row_ok = rows <= COUNT
    block_base = blocks + t * blocks_stride_t
    partial_base = partial + t * partial_stride_t

    sumsq = tl.zeros((ROWS,), dtype=tl.float32)
    d0 = tl.zeros((ROWS,), dtype=tl.float32)
    d1 = tl.zeros((ROWS,), dtype=tl.float32)
    d2 = tl.zeros((ROWS,), dtype=tl.float32)
    d3 = tl.zeros((ROWS,), dtype=tl.float32)

    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        col_ok = cols < H
        bv = tl.load(block_base + rows[:, None] * blocks_stride_c + cols[None, :],
                     (rows[:, None] < COUNT) & col_ok[None, :], 0.0).to(tl.float32)
        pv = tl.load(partial_base + cols, col_ok, 0.0).to(tl.float32)
        values = tl.where(rows[:, None] == COUNT, pv[None, :], bv)
        sumsq += tl.sum(values * values, axis=1)
        if NQ >= 1:
            q0 = tl.load(queries + 0 * H + cols, col_ok, 0.0).to(tl.float32)
            d0 += tl.sum(values * q0[None, :], axis=1)
        if NQ >= 2:
            q1 = tl.load(queries + 1 * H + cols, col_ok, 0.0).to(tl.float32)
            d1 += tl.sum(values * q1[None, :], axis=1)
        if NQ >= 3:
            q2 = tl.load(queries + 2 * H + cols, col_ok, 0.0).to(tl.float32)
            d2 += tl.sum(values * q2[None, :], axis=1)
        if NQ >= 4:
            q3 = tl.load(queries + 3 * H + cols, col_ok, 0.0).to(tl.float32)
            d3 += tl.sum(values * q3[None, :], axis=1)

    inv_rms = tl.rsqrt(sumsq / H + 1.0e-6)
    scale = inv_rms * tl.rsqrt(tl.full((), H, tl.float32))

    c0 = tl.zeros((ROWS,), dtype=tl.float32)
    c1 = tl.zeros((ROWS,), dtype=tl.float32)
    c2 = tl.zeros((ROWS,), dtype=tl.float32)
    c3 = tl.zeros((ROWS,), dtype=tl.float32)
    if NQ >= 1:
        s0 = tl.where(row_ok, d0 * scale, -float("inf"))
        p0 = tl.exp(s0 - tl.max(s0, axis=0))
        c0 = (p0 / tl.sum(p0, axis=0)) * inv_rms
    if NQ >= 2:
        s1 = tl.where(row_ok, d1 * scale, -float("inf"))
        p1 = tl.exp(s1 - tl.max(s1, axis=0))
        c1 = (p1 / tl.sum(p1, axis=0)) * inv_rms
    if NQ >= 3:
        s2 = tl.where(row_ok, d2 * scale, -float("inf"))
        p2 = tl.exp(s2 - tl.max(s2, axis=0))
        c2 = (p2 / tl.sum(p2, axis=0)) * inv_rms
    if NQ >= 4:
        s3 = tl.where(row_ok, d3 * scale, -float("inf"))
        p3 = tl.exp(s3 - tl.max(s3, axis=0))
        c3 = (p3 / tl.sum(p3, axis=0)) * inv_rms

    out_base = output + t * NQ * H
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        col_ok = cols < H
        bv = tl.load(block_base + rows[:, None] * blocks_stride_c + cols[None, :],
                     (rows[:, None] < COUNT) & col_ok[None, :], 0.0).to(tl.float32)
        pv = tl.load(partial_base + cols, col_ok, 0.0).to(tl.float32)
        values = tl.where(rows[:, None] == COUNT, pv[None, :], bv)
        if NQ >= 1:
            tl.store(out_base + 0 * H + cols, tl.sum(c0[:, None] * values, axis=0), col_ok)
        if NQ >= 2:
            tl.store(out_base + 1 * H + cols, tl.sum(c1[:, None] * values, axis=0), col_ok)
        if NQ >= 3:
            tl.store(out_base + 2 * H + cols, tl.sum(c2[:, None] * values, axis=0), col_ok)
        if NQ >= 4:
            tl.store(out_base + 3 * H + cols, tl.sum(c3[:, None] * values, axis=0), col_ok)


def attention_residual(block_states, partial, queries):
    """block_states [B, T, C, H], partial [B, T, H], queries [NQ, H] -> FP32 [B, T, NQ, H]."""
    hidden = partial.shape[-1]
    lead = partial.shape[:-1]
    count = block_states.shape[-2]
    partial = partial.reshape(-1, hidden)
    if partial.stride(-1) != 1:
        partial = partial.contiguous()
    if count:
        if block_states.ndim == 4 and block_states.shape[0] == 1 and block_states.stride(-1) == 1:
            blocks = block_states[0]
        else:
            blocks = block_states.reshape(partial.shape[0], count, hidden)
            if blocks.stride(-1) != 1:
                blocks = blocks.contiguous()
    else:
        blocks = None
    queries = queries.reshape(-1, hidden).contiguous()
    tokens, nq = partial.shape[0], queries.shape[0]
    result = torch.empty((tokens, nq, hidden), device=partial.device, dtype=torch.float32)
    rows = triton.next_power_of_2(count + 1)
    qs = triton.next_power_of_2(nq)

    if tokens == 1 and hidden >= 512 and nq <= 4:
        block_h = 128 if rows >= 8 else 256
        num_tiles = triton.cdiv(hidden, block_h)
        tiles_pad = triton.next_power_of_2(num_tiles)
        part_sumsq = torch.empty((num_tiles, rows), device=partial.device, dtype=torch.float32)
        part_dots = torch.empty((num_tiles, qs, rows), device=partial.device, dtype=torch.float32)
        blk_ptr = blocks if count else partial
        blk_sc = blocks.stride(1) if count else 0
        _residual_decode_p1[(num_tiles,)](
            blk_ptr, partial, queries, part_sumsq, part_dots,
            blk_sc, hidden, count, nq, rows, qs, block_h, num_warps=4,
        )
        _residual_decode_p2[(num_tiles,)](
            blk_ptr, partial, part_sumsq, part_dots, result,
            blk_sc, hidden, count, nq, rows, qs, block_h, num_tiles, tiles_pad, num_warps=4,
        )
        return result.reshape(*lead, nq, hidden)

    block_h = max(64, min(256, 4096 // rows))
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
