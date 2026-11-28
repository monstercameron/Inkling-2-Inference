"""Fused attention projections and online-softmax decode attention with sinks & relative bias."""

import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopFullAttention,
    Inkling2LoopSlidingAttention,
)

from .cuda_graph import StaticDecodeCache


@triton.jit
def _decode_attn_static_kernel(
    q_ptr, k_ptr, v_ptr, rel_logits_ptr, pos_ptr, sinks_ptr, gate_ptr, out_ptr,
    scaling,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    NUM_KV_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    KV_RING_CAP: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    """CUDA-Graph-safe decode attention: reads pos from GPU, computes ring/linear distances on-device."""
    head = tl.program_id(0)
    kv_head = head // NUM_KV_GROUPS
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + head * HEAD_DIM + d).to(tl.float32) * scaling

    pos = tl.load(pos_ptr).to(tl.int64)
    if SLIDING_WINDOW > 0:
        k_min = tl.maximum(pos - SLIDING_WINDOW + 1, 0)
        kv_len = pos - k_min + 1
    else:
        k_min = tl.zeros((), dtype=tl.int64)
        kv_len = pos + 1

    m_i = tl.load(sinks_ptr + head).to(tl.float32)
    l_i = 1.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    rel_head_base = head * REL_EXTENT
    kv_offs_base = tl.arange(0, BLOCK_KV)

    start = tl.zeros((), dtype=tl.int64)
    while start < kv_len:
        idx = start + kv_offs_base
        kv_mask = idx < kv_len
        k_pos = k_min + idx
        kv_slot = (k_pos & (KV_RING_CAP - 1)) if KV_RING_CAP > 0 else k_pos

        k_tile = tl.load(
            k_ptr + k_head_base + kv_slot[:, None] * k_stride_s + d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_tile * q[None, :], axis=1)

        dist = pos - k_pos
        valid_rel = kv_mask & (dist >= 0) & (dist < REL_EXTENT)
        safe_dist = tl.where(valid_rel, dist, 0)
        bias = tl.load(rel_logits_ptr + rel_head_base + safe_dist, mask=valid_rel, other=0.0).to(tl.float32)
        scores = tl.where(kv_mask, scores + bias, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(
            v_ptr + v_head_base + kv_slot[:, None] * v_stride_s + d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new
        start += BLOCK_KV

    attn_out = (acc / l_i).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(gate_ptr + head * HEAD_DIM + d).to(tl.float32)
    gated = attn_out * tl.sigmoid(gate)
    tl.store(out_ptr + head * HEAD_DIM + d, gated)


@triton.jit
def _decode_attn_gqa3_splitkv_p1(
    q_ptr, k_ptr, v_ptr, rel_logits_ptr, pos_ptr,
    part_out_ptr, part_m_ptr, part_l_ptr,
    scaling_log2,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    HEAD_DIM: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    KV_RING_CAP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    """CUDA-Graph-safe GQA-3 + Split-KV decode attention (pass 1): loads K/V once per 3 Q heads across all SMs."""
    kv_head = tl.program_id(0)
    split_id = tl.program_id(1)
    h0 = kv_head * 3
    h1 = h0 + 1
    h2 = h0 + 2
    d = tl.arange(0, HEAD_DIM)
    LOG2E: tl.constexpr = 1.4426950408889634

    q0 = tl.load(q_ptr + h0 * HEAD_DIM + d).to(tl.float32) * scaling_log2
    q1 = tl.load(q_ptr + h1 * HEAD_DIM + d).to(tl.float32) * scaling_log2
    q2 = tl.load(q_ptr + h2 * HEAD_DIM + d).to(tl.float32) * scaling_log2

    pos = tl.load(pos_ptr).to(tl.int64)
    if SLIDING_WINDOW > 0:
        k_min = tl.maximum(pos - SLIDING_WINDOW + 1, 0)
        kv_len = pos - k_min + 1
    else:
        k_min = tl.zeros((), dtype=tl.int64)
        kv_len = pos + 1

    total_blocks = (kv_len + BLOCK_KV - 1) // BLOCK_KV
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    start_blk = split_id * blocks_per_split
    end_blk = tl.minimum(start_blk + blocks_per_split, total_blocks)

    m0 = tl.full((), -float("inf"), dtype=tl.float32)
    m1 = tl.full((), -float("inf"), dtype=tl.float32)
    m2 = tl.full((), -float("inf"), dtype=tl.float32)
    l0 = tl.zeros((), dtype=tl.float32)
    l1 = tl.zeros((), dtype=tl.float32)
    l2 = tl.zeros((), dtype=tl.float32)
    acc0 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    acc1 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    acc2 = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    kv_offs_base = tl.arange(0, BLOCK_KV)

    blk = start_blk
    while blk < end_blk:
        idx = blk * BLOCK_KV + kv_offs_base
        kv_mask = idx < kv_len
        k_pos = k_min + idx
        kv_slot = (k_pos & (KV_RING_CAP - 1)) if KV_RING_CAP > 0 else k_pos

        k_tile = tl.load(
            k_ptr + k_head_base + kv_slot[:, None] * k_stride_s + d[None, :],
            mask=kv_mask[:, None], other=0.0,
        ).to(tl.float32)

        s0 = tl.sum(k_tile * q0[None, :], axis=1)
        s1 = tl.sum(k_tile * q1[None, :], axis=1)
        s2 = tl.sum(k_tile * q2[None, :], axis=1)

        dist = pos - k_pos
        valid_rel = kv_mask & (dist >= 0) & (dist < REL_EXTENT)
        safe_dist = tl.where(valid_rel, dist, 0)

        b0 = tl.load(rel_logits_ptr + h0 * REL_EXTENT + safe_dist, mask=valid_rel, other=0.0).to(tl.float32) * LOG2E
        b1 = tl.load(rel_logits_ptr + h1 * REL_EXTENT + safe_dist, mask=valid_rel, other=0.0).to(tl.float32) * LOG2E
        b2 = tl.load(rel_logits_ptr + h2 * REL_EXTENT + safe_dist, mask=valid_rel, other=0.0).to(tl.float32) * LOG2E

        s0 = tl.where(kv_mask, s0 + b0, -float("inf"))
        s1 = tl.where(kv_mask, s1 + b1, -float("inf"))
        s2 = tl.where(kv_mask, s2 + b2, -float("inf"))

        m0_n = tl.maximum(m0, tl.max(s0, axis=0))
        m1_n = tl.maximum(m1, tl.max(s1, axis=0))
        m2_n = tl.maximum(m2, tl.max(s2, axis=0))

        a0 = tl.where(m0 > -float("inf"), tl.exp2(m0 - m0_n), 0.0)
        a1 = tl.where(m1 > -float("inf"), tl.exp2(m1 - m1_n), 0.0)
        a2 = tl.where(m2 > -float("inf"), tl.exp2(m2 - m2_n), 0.0)

        p0 = tl.where(kv_mask, tl.exp2(s0 - m0_n), 0.0)
        p1 = tl.where(kv_mask, tl.exp2(s1 - m1_n), 0.0)
        p2 = tl.where(kv_mask, tl.exp2(s2 - m2_n), 0.0)

        l0 = l0 * a0 + tl.sum(p0, axis=0)
        l1 = l1 * a1 + tl.sum(p1, axis=0)
        l2 = l2 * a2 + tl.sum(p2, axis=0)

        v_tile = tl.load(
            v_ptr + v_head_base + kv_slot[:, None] * v_stride_s + d[None, :],
            mask=kv_mask[:, None], other=0.0,
        ).to(tl.float32)

        acc0 = acc0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0)
        acc1 = acc1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0)
        acc2 = acc2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0)

        m0, m1, m2 = m0_n, m1_n, m2_n
        blk += 1

    i0 = h0 * NUM_SPLITS + split_id
    i1 = h1 * NUM_SPLITS + split_id
    i2 = h2 * NUM_SPLITS + split_id
    tl.store(part_m_ptr + i0, m0)
    tl.store(part_m_ptr + i1, m1)
    tl.store(part_m_ptr + i2, m2)
    tl.store(part_l_ptr + i0, l0)
    tl.store(part_l_ptr + i1, l1)
    tl.store(part_l_ptr + i2, l2)
    tl.store(part_out_ptr + i0 * HEAD_DIM + d, acc0)
    tl.store(part_out_ptr + i1 * HEAD_DIM + d, acc1)
    tl.store(part_out_ptr + i2 * HEAD_DIM + d, acc2)


@triton.jit
def _decode_attn_gqa3_splitkv_p2(
    part_out_ptr, part_m_ptr, part_l_ptr, sinks_ptr, gate_ptr, out_ptr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-KV reduction + learned sink + sigmoid output gate (pass 2)."""
    head = tl.program_id(0)
    d = tl.arange(0, HEAD_DIM)
    s_offs = tl.arange(0, NUM_SPLITS)
    base = head * NUM_SPLITS
    LOG2E: tl.constexpr = 1.4426950408889634

    m_s = tl.load(part_m_ptr + base + s_offs)
    l_s = tl.load(part_l_ptr + base + s_offs)
    sink_m = tl.load(sinks_ptr + head).to(tl.float32) * LOG2E

    m_max = tl.maximum(sink_m, tl.max(m_s, axis=0))
    w_s = tl.where(l_s > 0.0, tl.exp2(m_s - m_max), 0.0)
    l_tot = tl.exp2(sink_m - m_max) + tl.sum(w_s * l_s, axis=0)

    po = tl.load(part_out_ptr + (base + s_offs[:, None]) * HEAD_DIM + d[None, :])
    acc = tl.sum(tl.where(l_s[:, None] > 0.0, w_s[:, None] * po, 0.0), axis=0)

    attn_out = (acc / l_tot).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(gate_ptr + head * HEAD_DIM + d).to(tl.float32)
    tl.store(out_ptr + head * HEAD_DIM + d, attn_out * tl.sigmoid(gate))


@triton.jit
def _verify_attn_gqa3_splitkv_p1(
    q_ptr, k_ptr, v_ptr, rel_logits_ptr, pos_ptr,
    part_out_ptr, part_m_ptr, part_l_ptr,
    scaling_log2,
    q_stride_h, q_stride_t,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    NUM_HEADS: tl.constexpr,
    Q_LEN: tl.constexpr,
    Q_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    KV_RING_CAP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    """CUDA-Graph-safe Tensor-Core Split-KV GQA-3 verify attention (pass 1).

    Each CTA owns (kv_head, split_id) and loads K/V once for all 3 * Q_LEN query rows (e.g. 24 rows for M=8),
    evaluating Q@K^T and P@V via Tensor-Core tl.dot (inspired by Strata's ink_attn_tc.cuh).
    """
    kv_head = tl.program_id(0)
    split_id = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    r = tl.arange(0, Q_PAD)
    q_valid = r < (3 * Q_LEN)
    t_row = r // 3
    g_row = r % 3
    h_row = kv_head * 3 + g_row
    LOG2E: tl.constexpr = 1.4426950408889634

    q_tile = tl.load(
        q_ptr + h_row[:, None] * q_stride_h + t_row[:, None] * q_stride_t + d[None, :],
        mask=q_valid[:, None], other=0.0,
    ).to(tl.bfloat16)

    pos0 = tl.load(pos_ptr).to(tl.int64)
    if SLIDING_WINDOW > 0:
        k_min = tl.maximum(pos0 - SLIDING_WINDOW + 1, 0)
    else:
        k_min = tl.zeros((), dtype=tl.int64)
    k_end = pos0 + Q_LEN
    kv_len = k_end - k_min

    total_blocks = (kv_len + BLOCK_KV - 1) // BLOCK_KV
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    start_blk = split_id * blocks_per_split
    end_blk = tl.minimum(start_blk + blocks_per_split, total_blocks)

    m_i = tl.full((Q_PAD,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((Q_PAD,), dtype=tl.float32)
    acc = tl.zeros((Q_PAD, HEAD_DIM), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    kv_offs_base = tl.arange(0, BLOCK_KV)
    rel_row_base = (t_row * NUM_HEADS + h_row) * REL_EXTENT

    blk = start_blk
    while blk < end_blk:
        idx = blk * BLOCK_KV + kv_offs_base
        k_pos = k_min + idx
        kv_mask = k_pos < k_end
        kv_slot = (k_pos & (KV_RING_CAP - 1)) if KV_RING_CAP > 0 else k_pos

        k_tile = tl.load(
            k_ptr + k_head_base + kv_slot[:, None] * k_stride_s + d[None, :],
            mask=kv_mask[:, None], other=0.0,
        ).to(tl.bfloat16)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scaling_log2

        dist = (pos0 + t_row[:, None]) - k_pos[None, :]
        if SLIDING_WINDOW > 0:
            causal_ok = q_valid[:, None] & kv_mask[None, :] & (dist >= 0) & (dist < SLIDING_WINDOW)
        else:
            causal_ok = q_valid[:, None] & kv_mask[None, :] & (dist >= 0)
        valid_rel = causal_ok & (dist < REL_EXTENT)
        safe_dist = tl.where(valid_rel, dist, 0)
        bias = tl.load(
            rel_logits_ptr + rel_row_base[:, None] + safe_dist,
            mask=valid_rel, other=0.0,
        ).to(tl.float32) * LOG2E
        scores = tl.where(causal_ok, scores + bias, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_i > -float("inf"), tl.exp2(m_i - m_new), 0.0)
        p = tl.where(causal_ok, tl.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_tile = tl.load(
            v_ptr + v_head_base + kv_slot[:, None] * v_stride_s + d[None, :],
            mask=kv_mask[:, None], other=0.0,
        ).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
        m_i = m_new
        blk += 1

    slot_idx = (t_row * NUM_HEADS + h_row) * NUM_SPLITS + split_id
    tl.store(part_m_ptr + slot_idx, m_i, mask=q_valid)
    tl.store(part_l_ptr + slot_idx, l_i, mask=q_valid)
    tl.store(part_out_ptr + slot_idx[:, None] * HEAD_DIM + d[None, :], acc, mask=q_valid[:, None])


@triton.jit
def _verify_attn_gqa3_splitkv_p2(
    part_out_ptr, part_m_ptr, part_l_ptr, sinks_ptr, gate_ptr, out_ptr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-KV reduction + learned sink + sigmoid output gate for multi-token verify (pass 2)."""
    row = tl.program_id(0)  # t * NUM_HEADS + head
    d = tl.arange(0, HEAD_DIM)
    s_offs = tl.arange(0, NUM_SPLITS)
    base = row * NUM_SPLITS
    LOG2E: tl.constexpr = 1.4426950408889634

    m_s = tl.load(part_m_ptr + base + s_offs)
    l_s = tl.load(part_l_ptr + base + s_offs)
    sink_m = tl.load(sinks_ptr + row).to(tl.float32) * LOG2E

    m_max = tl.maximum(sink_m, tl.max(m_s, axis=0))
    w_s = tl.where(l_s > 0.0, tl.exp2(m_s - m_max), 0.0)
    l_tot = tl.exp2(sink_m - m_max) + tl.sum(w_s * l_s, axis=0)

    po = tl.load(part_out_ptr + (base + s_offs[:, None]) * HEAD_DIM + d[None, :])
    acc = tl.sum(tl.where(l_s[:, None] > 0.0, w_s[:, None] * po, 0.0), axis=0)

    attn_out = (acc / l_tot).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(gate_ptr + row * HEAD_DIM + d).to(tl.float32)
    tl.store(out_ptr + row * HEAD_DIM + d, attn_out * tl.sigmoid(gate))


def decode_attention_gated_static(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_logits: torch.Tensor,
    pos_gpu: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor,
    scaling: float,
    num_kv_groups: int,
    rel_extent: int,
    sliding_window: int,
    kv_ring_cap: int = 0,
    split_scratch=None,
) -> torch.Tensor:
    num_heads, head_dim = query.shape[1], query.shape[3]
    q_flat = query.reshape(num_heads, head_dim).contiguous()
    rel_flat = rel_logits.reshape(num_heads, rel_extent).contiguous()
    sinks_flat = sinks.reshape(num_heads).contiguous()
    gate_flat = gate.reshape(num_heads, head_dim).contiguous()
    out = torch.empty((1, 1, num_heads * head_dim), device=query.device, dtype=query.dtype)
    ring_cap = kv_ring_cap if kv_ring_cap > 0 else sliding_window

    if num_kv_groups == 3 and (num_heads % 3 == 0):
        num_kv_heads = num_heads // 3
        if sliding_window > 0:
            num_splits, block_kv = 8, 64
        else:
            num_splits, block_kv = 16, 32
        if split_scratch is not None:
            part_out, part_m, part_l = split_scratch
        else:
            part_out = torch.empty((num_heads, num_splits, head_dim), dtype=torch.float32, device=query.device)
            part_m = torch.empty((num_heads, num_splits), dtype=torch.float32, device=query.device)
            part_l = torch.empty((num_heads, num_splits), dtype=torch.float32, device=query.device)
        scaling_log2 = scaling * 1.4426950408889634
        _decode_attn_gqa3_splitkv_p1[(num_kv_heads, num_splits)](
            q_flat, key, value, rel_flat, pos_gpu,
            part_out, part_m, part_l,
            scaling_log2,
            key.stride(1), key.stride(2),
            value.stride(1), value.stride(2),
            HEAD_DIM=head_dim,
            REL_EXTENT=rel_extent,
            SLIDING_WINDOW=sliding_window,
            KV_RING_CAP=ring_cap,
            NUM_SPLITS=num_splits,
            BLOCK_KV=block_kv,
            num_warps=4,
        )
        _decode_attn_gqa3_splitkv_p2[(num_heads,)](
            part_out, part_m, part_l, sinks_flat, gate_flat, out,
            HEAD_DIM=head_dim,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )
        return out

    _decode_attn_static_kernel[(num_heads,)](
        q_flat, key, value, rel_flat, pos_gpu, sinks_flat, gate_flat, out,
        scaling,
        key.stride(1), key.stride(2),
        value.stride(1), value.stride(2),
        NUM_KV_GROUPS=num_kv_groups,
        HEAD_DIM=head_dim,
        REL_EXTENT=rel_extent,
        SLIDING_WINDOW=sliding_window,
        KV_RING_CAP=ring_cap,
        BLOCK_KV=64,
    )
    return out


def verify_attention_gated_static(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_logits: torch.Tensor,
    pos_gpu: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor,
    scaling: float,
    num_kv_groups: int,
    rel_extent: int,
    sliding_window: int,
    kv_ring_cap: int = 0,
    split_scratch=None,
) -> torch.Tensor:
    """CUDA-Graph-safe multi-token verify attention on StaticDecodeCache (GQA-3 shared K/V + Tensor Cores)."""
    _, num_heads, q_len, head_dim = query.shape
    num_kv_heads = num_heads // num_kv_groups
    ring_cap = kv_ring_cap if kv_ring_cap > 0 else sliding_window
    rel_c = rel_logits.reshape(q_len * num_heads, rel_extent).contiguous()
    sinks_c = sinks.reshape(q_len * num_heads).contiguous()
    gate_c = gate.reshape(q_len * num_heads, head_dim).contiguous()
    out = torch.empty((1, q_len, num_heads * head_dim), device=query.device, dtype=query.dtype)

    num_splits = 8 if sliding_window > 0 else 16
    block_kv = 32
    q_pad = max(16, triton.next_power_of_2(num_kv_groups * q_len))
    if split_scratch is not None:
        part_out, part_m, part_l = split_scratch
    else:
        part_out = torch.empty((q_len * num_heads, num_splits, head_dim), dtype=torch.float32, device=query.device)
        part_m = torch.empty((q_len * num_heads, num_splits), dtype=torch.float32, device=query.device)
        part_l = torch.empty((q_len * num_heads, num_splits), dtype=torch.float32, device=query.device)

    scaling_log2 = scaling * 1.4426950408889634
    _verify_attn_gqa3_splitkv_p1[(num_kv_heads, num_splits)](
        query, key, value, rel_c, pos_gpu,
        part_out, part_m, part_l,
        scaling_log2,
        query.stride(1), query.stride(2),
        key.stride(1), key.stride(2),
        value.stride(1), value.stride(2),
        NUM_HEADS=num_heads,
        Q_LEN=q_len,
        Q_PAD=q_pad,
        HEAD_DIM=head_dim,
        REL_EXTENT=rel_extent,
        SLIDING_WINDOW=sliding_window,
        KV_RING_CAP=ring_cap,
        NUM_SPLITS=num_splits,
        BLOCK_KV=block_kv,
        num_warps=4,
    )
    _verify_attn_gqa3_splitkv_p2[(q_len * num_heads,)](
        part_out, part_m, part_l, sinks_c, gate_c, out,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out


@triton.jit
def _decode_attn_kernel(
    q_ptr, k_ptr, v_ptr, rel_logits_ptr, rel_dist_ptr, sinks_ptr, gate_ptr, out_ptr,
    kv_len,
    scaling,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    NUM_KV_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    head = tl.program_id(0)
    kv_head = head // NUM_KV_GROUPS
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + head * HEAD_DIM + d).to(tl.float32) * scaling

    # Initialize online softmax with the learned attention sink logit (absorbs probability mass, adds 0 to output).
    m_i = tl.load(sinks_ptr + head).to(tl.float32)
    l_i = 1.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    rel_head_base = head * REL_EXTENT
    kv_offs_base = tl.arange(0, BLOCK_KV)

    for start in range(0, kv_len, BLOCK_KV):
        kv_offs = start + kv_offs_base
        kv_mask = kv_offs < kv_len

        k_tile = tl.load(
            k_ptr + k_head_base + kv_offs[:, None] * k_stride_s + d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_tile * q[None, :], axis=1)

        dist = tl.load(rel_dist_ptr + kv_offs, mask=kv_mask, other=-1)
        valid_rel = kv_mask & (dist >= 0) & (dist < REL_EXTENT)
        safe_dist = tl.where(valid_rel, dist, 0)
        bias = tl.load(rel_logits_ptr + rel_head_base + safe_dist, mask=valid_rel, other=0.0).to(tl.float32)
        scores = tl.where(kv_mask, scores + bias, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(
            v_ptr + v_head_base + kv_offs[:, None] * v_stride_s + d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new

    attn_out = (acc / l_i).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(gate_ptr + head * HEAD_DIM + d).to(tl.float32)
    gated = attn_out * tl.sigmoid(gate)
    tl.store(out_ptr + head * HEAD_DIM + d, gated)


@triton.jit
def _prefill_attn_relbias_kernel(
    q_ptr, k_ptr, v_ptr, rel_ptr, proj_ptr, sinks_ptr, gate_ptr, out_ptr,
    q_len, kv_len,
    scaling_log2,
    q_stride_h, q_stride_s,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    rel_stride_s, rel_stride_h,
    sinks_stride_s,
    gate_stride_s,
    NUM_HEADS: tl.constexpr,
    NUM_KV_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """Split-loop FlashAttention-2 prefill with exp2, sinks, causal/SWA mask, output gate, and in-kernel relative bias.

    For full attention, KV tiles beyond REL_EXTENT run in a fast mask-free, bias-free FlashAttention loop using
    hardware exp2; only tiles within REL_EXTENT compute the diagonal relative bias in registers.
    Accepts strided sinks and gate tensors directly from fused projection splits (zero copy).
    """
    q_blk = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // NUM_KV_GROUPS

    q_start = q_blk * BLOCK_Q
    q_offs = q_start + tl.arange(0, BLOCK_Q)
    q_mask = q_offs < q_len
    d = tl.arange(0, HEAD_DIM)
    dr = tl.arange(0, D_REL)
    LOG2E: tl.constexpr = 1.4426950408889634

    q_tile = tl.load(q_ptr + head * q_stride_h + q_offs[:, None] * q_stride_s + d[None, :],
                     mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.load(sinks_ptr + q_offs * sinks_stride_s + head, mask=q_mask, other=-float("inf")).to(tl.float32) * LOG2E
    l_i = tl.full((BLOCK_Q,), 1.0, tl.float32)
    acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    kv_base = tl.arange(0, BLOCK_KV)

    pos_offset = kv_len - q_len
    max_q = tl.minimum(q_start + BLOCK_Q - 1, q_len - 1)
    k_limit = tl.minimum(kv_len, pos_offset + max_q + 1)
    if SLIDING_WINDOW > 0:
        min_k = tl.maximum(0, pos_offset + q_start - SLIDING_WINDOW + 1)
        k_start = (min_k // BLOCK_KV) * BLOCK_KV
        k_rel_start = k_start
    else:
        k_start = 0
        raw_rel = pos_offset + q_start - REL_EXTENT - BLOCK_KV + 2
        k_rel_start = tl.maximum(0, (raw_rel // BLOCK_KV) * BLOCK_KV)
        k_rel_start = tl.minimum(k_rel_start, k_limit)

    # Loop 1: Full-attention prefix beyond REL_EXTENT (strictly causal, zero bias/mask overhead).
    while k_start < k_rel_start:
        kv_offs = k_start + kv_base
        k_tile = tl.load(k_ptr + k_head_base + kv_offs[:, None] * k_stride_s + d[None, :]).to(tl.bfloat16)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scaling_log2
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_tile = tl.load(v_ptr + v_head_base + kv_offs[:, None] * v_stride_s + d[None, :]).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
        m_i = m_new
        k_start += BLOCK_KV

    # Loop 2: Relative-bias + causal/SWA region.
    rel_tile = tl.load(rel_ptr + q_offs[:, None] * rel_stride_s + head * rel_stride_h + dr[None, :],
                       mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
    band = tl.arange(0, BLOCK_Q)[:, None] - kv_base[None, :] + (BLOCK_KV - 1)
    w_offs = tl.arange(0, WINDOW)

    while k_start < k_limit:
        kv_offs = k_start + kv_base
        kv_mask = kv_offs < kv_len
        k_tile = tl.load(k_ptr + k_head_base + kv_offs[:, None] * k_stride_s + d[None, :],
                         mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scaling_log2
        dist = pos_offset + q_offs[:, None] - kv_offs[None, :]
        if SLIDING_WINDOW > 0:
            causal_ok = q_mask[:, None] & kv_mask[None, :] & (dist >= 0) & (dist < SLIDING_WINDOW)
        else:
            causal_ok = q_mask[:, None] & kv_mask[None, :] & (dist >= 0)

        win_start = pos_offset + q_start - k_start - (BLOCK_KV - 1)
        if win_start < REL_EXTENT:
            cols = win_start + w_offs
            proj = tl.load(proj_ptr + dr[:, None] * REL_EXTENT + cols[None, :],
                           mask=(cols[None, :] >= 0) & (cols[None, :] < REL_EXTENT), other=0.0).to(tl.bfloat16)
            window_bias = tl.dot(rel_tile, proj).to(tl.bfloat16).to(tl.float32)
            bias = tl.gather(window_bias, band, axis=1) * LOG2E
            scores += tl.where(causal_ok & (dist < REL_EXTENT), bias, 0.0)
        scores = tl.where(causal_ok, scores, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_tile = tl.load(v_ptr + v_head_base + kv_offs[:, None] * v_stride_s + d[None, :],
                         mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
        m_i = m_new
        k_start += BLOCK_KV

    attn_out = (acc / l_i[:, None]).to(tl.bfloat16).to(tl.float32)
    gate_offs = q_offs[:, None] * gate_stride_s + head * HEAD_DIM + d[None, :]
    gate = tl.load(gate_ptr + gate_offs, mask=q_mask[:, None], other=0.0).to(tl.float32)
    out_offs = q_offs[:, None] * (NUM_HEADS * HEAD_DIM) + head * HEAD_DIM + d[None, :]
    tl.store(out_ptr + out_offs, (attn_out * tl.sigmoid(gate)).to(tl.bfloat16), mask=q_mask[:, None])


def prefill_attention_relbias(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor,
    scaling: float,
    num_kv_groups: int,
    rel_extent: int,
    sliding_window: int,
    block_q: int = 32,
    block_kv: int = 32,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    """Prefill attention taking per-token relative states [1, Q, H, d_rel] and proj [d_rel, rel_extent]."""
    _, num_heads, q_len, head_dim = query.shape
    kv_len = key.shape[2]
    rel_c = rel_states if rel_states.stride(-1) == 1 else rel_states.contiguous()
    proj_c = rel_proj if rel_proj.is_contiguous() else rel_proj.contiguous()
    sinks_c = sinks if sinks.stride(-1) == 1 else sinks.contiguous()
    gate_c = gate if gate.stride(-1) == 1 else gate.contiguous()
    out = torch.empty((1, q_len, num_heads * head_dim), device=query.device, dtype=query.dtype)
    scaling_log2 = scaling * 1.4426950408889634
    _prefill_attn_relbias_kernel[(triton.cdiv(q_len, block_q), num_heads)](
        query, key, value, rel_c, proj_c, sinks_c, gate_c, out,
        q_len, kv_len, scaling_log2,
        query.stride(1), query.stride(2),
        key.stride(1), key.stride(2),
        value.stride(1), value.stride(2),
        rel_c.stride(1), rel_c.stride(2),
        sinks_c.stride(1),
        gate_c.stride(1),
        NUM_HEADS=num_heads,
        NUM_KV_GROUPS=num_kv_groups,
        HEAD_DIM=head_dim,
        D_REL=rel_c.shape[-1],
        REL_EXTENT=rel_extent,
        SLIDING_WINDOW=sliding_window,
        BLOCK_Q=block_q,
        BLOCK_KV=block_kv,
        WINDOW=triton.next_power_of_2(block_q + block_kv - 1),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def decode_attention_gated(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_logits: torch.Tensor,
    rel_dist: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor,
    scaling: float,
    num_kv_groups: int,
    rel_extent: int,
) -> torch.Tensor:
    """Single-token online softmax attention with learned sinks, relative bias, and output sigmoid gate."""
    num_heads, head_dim = query.shape[1], query.shape[3]
    kv_len = key.shape[2]
    q_flat = query.reshape(num_heads, head_dim).contiguous()
    rel_flat = rel_logits.reshape(num_heads, rel_extent).contiguous()
    dist_flat = rel_dist.reshape(kv_len).contiguous()
    sinks_flat = sinks.reshape(num_heads).contiguous()
    gate_flat = gate.reshape(num_heads, head_dim).contiguous()
    out = torch.empty((1, 1, num_heads * head_dim), device=query.device, dtype=query.dtype)
    _decode_attn_kernel[(num_heads,)](
        q_flat, key, value, rel_flat, dist_flat, sinks_flat, gate_flat, out,
        kv_len, scaling,
        key.stride(1), key.stride(2),
        value.stride(1), value.stride(2),
        NUM_KV_GROUPS=num_kv_groups,
        HEAD_DIM=head_dim,
        REL_EXTENT=rel_extent,
        BLOCK_KV=64,
    )
    return out


def install_fused_attention(model):
    """Fuse attention input linear projections (zero extra VRAM) and single-token decode attention."""
    for module in model.modules():
        if not isinstance(module, (Inkling2LoopSlidingAttention, Inkling2LoopFullAttention)):
            continue
        is_sliding = isinstance(module, Inkling2LoopSlidingAttention)
        q_w = module.q_proj.linear.weight
        gate_w = module.o_proj.gate_proj.weight
        rel_w = module.relative_position_bias.linear.weight
        sink_w = module.sink_proj.weight
        k_w = module.k_proj.linear.weight
        v_w = module.v_proj.linear.weight

        q_dim = q_w.shape[0]
        gate_dim = gate_w.shape[0]
        rel_dim = rel_w.shape[0]
        sink_dim = sink_w.shape[0]
        k_dim = k_w.shape[0]
        v_dim = v_w.shape[0]

        if not (q_w.dtype == gate_w.dtype == rel_w.dtype == sink_w.dtype == k_w.dtype == v_w.dtype):
            continue

        # Concatenate into a single contiguous buffer and rebind slice views (zero extra VRAM).
        parts = [q_w.data, gate_w.data, rel_w.data, sink_w.data]
        if is_sliding:
            parts.extend([k_w.data, v_w.data])
        fused = torch.cat(parts, dim=0).contiguous()
        qgrs_end = q_dim + gate_dim + rel_dim + sink_dim
        module._fused_qgrs = fused[:qgrs_end]
        module._fused_all = fused if is_sliding else None
        module._fused_splits = (q_dim, gate_dim, rel_dim, sink_dim, k_dim, v_dim)

        offset = 0
        module.q_proj.linear.weight = nn.Parameter(fused[offset:offset + q_dim], requires_grad=False)
        offset += q_dim
        module.o_proj.gate_proj.weight = nn.Parameter(fused[offset:offset + gate_dim], requires_grad=False)
        offset += gate_dim
        module.relative_position_bias.linear.weight = nn.Parameter(fused[offset:offset + rel_dim], requires_grad=False)
        offset += rel_dim
        module.sink_proj.weight = nn.Parameter(fused[offset:offset + sink_dim], requires_grad=False)
        offset += sink_dim
        if is_sliding:
            module.k_proj.linear.weight = nn.Parameter(fused[offset:offset + k_dim], requires_grad=False)
            offset += k_dim
            module.v_proj.linear.weight = nn.Parameter(fused[offset:offset + v_dim], requires_grad=False)

        original_forward = module.forward

        if is_sliding:
            def sliding_forward(
                self,
                hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=None,
                cache=None,
                key_hidden_states=None,
                value_hidden_states=None,
                cache_offset=0,
                original=original_forward,
                **kwargs,
            ):
                if hidden_states.shape[0] != 1 or conv_mask is not None or (hidden_states.shape[1] == 1 and attention_mask is not None):
                    return original(
                        hidden_states, attention_mask, relative_distance,
                        conv_mask=conv_mask, cache=cache,
                        key_hidden_states=key_hidden_states, value_hidden_states=value_hidden_states,
                        cache_offset=cache_offset, **kwargs,
                    )
                q_len = hidden_states.shape[1]
                cache_layer_idx = self.layer_idx + cache_offset
                pos_ids = kwargs["position_ids"]
                q_dim, gate_dim, rel_dim, sink_dim, k_dim, v_dim = self._fused_splits
                if key_hidden_states is None and value_hidden_states is None:
                    proj = F.linear(hidden_states, self._fused_all)
                    q_raw, gate_raw, rel_raw, sinks, k_raw, v_raw = proj.split(
                        (q_dim, gate_dim, rel_dim, sink_dim, k_dim, v_dim), dim=-1
                    )
                    k_in = v_in = hidden_states
                else:
                    proj = F.linear(hidden_states, self._fused_qgrs)
                    q_raw, gate_raw, rel_raw, sinks = proj.split((q_dim, gate_dim, rel_dim, sink_dim), dim=-1)
                    k_in = hidden_states if key_hidden_states is None else key_hidden_states
                    v_in = hidden_states if value_hidden_states is None else value_hidden_states
                    k_raw = F.linear(k_in, self.k_proj.linear.weight)
                    v_raw = F.linear(v_in, self.v_proj.linear.weight)

                q_states = self.q_proj.norm(q_raw.view(1, q_len, self.num_heads, self.head_dim), pos_ids, transpose_output=True)
                k_conv = self.k_proj.sconv(k_raw, k_in, cache=cache, conv_mask=None, cache_offset=cache_offset, **kwargs)
                k_states = self.k_proj.norm(k_conv.view(1, q_len, self.num_key_value_heads, self.head_dim), transpose_output=True)
                v_conv = self.v_proj.sconv(v_raw, v_in, cache=cache, conv_mask=None, cache_offset=cache_offset, **kwargs)
                v_states = self.v_proj.norm(v_conv.view(1, q_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
                if cache is not None:
                    k_states, v_states = cache.update(k_states, v_states, cache_layer_idx, kwargs=kwargs)

                rel_states = self.relative_position_bias.norm(
                    rel_raw.view(1, q_len, self.num_heads, -1), pos_ids
                )
                if q_len == 1:
                    rel_logits = rel_states @ self.relative_position_bias.proj
                    if isinstance(cache, StaticDecodeCache):
                        gated = decode_attention_gated_static(
                            q_states, k_states, v_states, rel_logits, cache.pos_gpu, sinks, gate_raw,
                            self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                            kv_ring_cap=cache.swa_ring_cap,
                            split_scratch=cache.split_scratch(self.num_heads, self.head_dim, 8),
                        )
                    else:
                        gated = decode_attention_gated(
                            q_states, k_states, v_states, rel_logits, relative_distance, sinks, gate_raw,
                            self.scaling, self.num_key_value_groups, self.rel_extent,
                        )
                elif isinstance(cache, StaticDecodeCache):
                    rel_logits = rel_states @ self.relative_position_bias.proj
                    gated = verify_attention_gated_static(
                        q_states, k_states, v_states, rel_logits, cache.verify_pos0_gpu, sinks, gate_raw,
                        self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                        kv_ring_cap=cache.swa_ring_cap,
                        split_scratch=cache.verify_split_scratch(self.num_heads, self.head_dim, q_len, 8),
                    )
                else:
                    gated = prefill_attention_relbias(
                        q_states, k_states, v_states, rel_states, self.relative_position_bias.proj, sinks, gate_raw,
                        self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                        block_q=32, block_kv=32, num_warps=4, num_stages=3,
                    )
                return self.o_proj.linear(gated), None

            module.forward = types.MethodType(sliding_forward, module)
        else:
            def full_forward(
                self,
                hidden_states,
                key_hidden_states,
                value_hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=None,
                cache=None,
                cache_offset=0,
                original=original_forward,
                **kwargs,
            ):
                if hidden_states.shape[0] != 1 or conv_mask is not None or (hidden_states.shape[1] == 1 and attention_mask is not None):
                    return original(
                        hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance,
                        conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
                    )
                q_len = hidden_states.shape[1]
                cache_layer_idx = self.layer_idx + cache_offset
                pos_ids = kwargs["position_ids"]
                q_dim, gate_dim, rel_dim, sink_dim, _, _ = self._fused_splits
                proj = F.linear(hidden_states, self._fused_qgrs)
                q_raw, gate_raw, rel_raw, sinks = proj.split((q_dim, gate_dim, rel_dim, sink_dim), dim=-1)
                q_states = self.q_proj.norm(q_raw.view(1, q_len, self.num_heads, self.head_dim), pos_ids, transpose_output=True)
                k_states = self.k_proj(
                    key_hidden_states, cache=cache, conv_mask=None, cache_offset=cache_offset, **kwargs
                )
                v_states = self.v_proj(
                    value_hidden_states, cache=cache, conv_mask=None, cache_offset=cache_offset, **kwargs
                )
                if cache is not None:
                    k_states, v_states = cache.update(k_states, v_states, cache_layer_idx, kwargs=kwargs)

                rel_states = self.relative_position_bias.norm(
                    rel_raw.view(1, q_len, self.num_heads, -1), pos_ids
                )
                if q_len == 1:
                    rel_logits = rel_states @ self.relative_position_bias.proj
                    if isinstance(cache, StaticDecodeCache):
                        gated = decode_attention_gated_static(
                            q_states, k_states, v_states, rel_logits, cache.pos_gpu, sinks, gate_raw,
                            self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                            kv_ring_cap=0,
                            split_scratch=cache.split_scratch(self.num_heads, self.head_dim, 16),
                        )
                    else:
                        gated = decode_attention_gated(
                            q_states, k_states, v_states, rel_logits, relative_distance, sinks, gate_raw,
                            self.scaling, self.num_key_value_groups, self.rel_extent,
                        )
                elif isinstance(cache, StaticDecodeCache):
                    rel_logits = rel_states @ self.relative_position_bias.proj
                    gated = verify_attention_gated_static(
                        q_states, k_states, v_states, rel_logits, cache.verify_pos0_gpu, sinks, gate_raw,
                        self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                        kv_ring_cap=0,
                        split_scratch=cache.verify_split_scratch(self.num_heads, self.head_dim, q_len, 16),
                    )
                else:
                    bkv = 64 if k_states.shape[2] >= 4096 else 32
                    nstg = 2 if bkv == 64 else 3
                    gated = prefill_attention_relbias(
                        q_states, k_states, v_states, rel_states, self.relative_position_bias.proj, sinks, gate_raw,
                        self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                        block_q=32, block_kv=bkv, num_warps=4, num_stages=nstg,
                    )
                return self.o_proj.linear(gated), None

            module.forward = types.MethodType(full_forward, module)
