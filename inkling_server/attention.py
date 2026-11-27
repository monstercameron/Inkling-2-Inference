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
    BLOCK_KV: tl.constexpr,
):
    """CUDA-Graph-safe decode attention: reads pos from GPU, computes ring/linear distances on-device."""
    head = tl.program_id(0)
    kv_head = head // NUM_KV_GROUPS
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + head * HEAD_DIM + d).to(tl.float32) * scaling

    pos = tl.load(pos_ptr).to(tl.int64)
    kv_len = tl.minimum(pos + 1, SLIDING_WINDOW) if SLIDING_WINDOW > 0 else (pos + 1)

    m_i = tl.load(sinks_ptr + head).to(tl.float32)
    l_i = 1.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    rel_head_base = head * REL_EXTENT
    kv_offs_base = tl.arange(0, BLOCK_KV)

    start = tl.zeros((), dtype=tl.int64)
    while start < kv_len:
        kv_offs = start + kv_offs_base
        kv_mask = kv_offs < kv_len

        k_tile = tl.load(
            k_ptr + k_head_base + kv_offs[:, None] * k_stride_s + d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_tile * q[None, :], axis=1)

        if SLIDING_WINDOW > 0:
            dist = (pos - kv_offs) & (SLIDING_WINDOW - 1)
        else:
            dist = pos - kv_offs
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
        start += BLOCK_KV

    attn_out = (acc / l_i).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(gate_ptr + head * HEAD_DIM + d).to(tl.float32)
    gated = attn_out * tl.sigmoid(gate)
    tl.store(out_ptr + head * HEAD_DIM + d, gated)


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
) -> torch.Tensor:
    num_heads, head_dim = query.shape[1], query.shape[3]
    q_flat = query.reshape(num_heads, head_dim).contiguous()
    rel_flat = rel_logits.reshape(num_heads, rel_extent).contiguous()
    sinks_flat = sinks.reshape(num_heads).contiguous()
    gate_flat = gate.reshape(num_heads, head_dim).contiguous()
    out = torch.empty((1, 1, num_heads * head_dim), device=query.device, dtype=query.dtype)
    _decode_attn_static_kernel[(num_heads,)](
        q_flat, key, value, rel_flat, pos_gpu, sinks_flat, gate_flat, out,
        scaling,
        key.stride(1), key.stride(2),
        value.stride(1), value.stride(2),
        NUM_KV_GROUPS=num_kv_groups,
        HEAD_DIM=head_dim,
        REL_EXTENT=rel_extent,
        SLIDING_WINDOW=sliding_window,
        BLOCK_KV=64,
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
    scaling,
    q_stride_h, q_stride_s,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    rel_stride_s, rel_stride_h,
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
    """FlashAttention-2 prefill with sinks, causal/SWA mask, fused output gate and in-kernel relative bias.

    The relative bias for a (BLOCK_Q, BLOCK_KV) tile only spans BLOCK_Q + BLOCK_KV - 1 distinct distances,
    so it is computed as rel_states[BLOCK_Q, D_REL] @ proj[D_REL, window] on tensor cores (rounded to BF16
    like the reference matmul) and gathered along the diagonal in registers, instead of materializing the
    [q_len, heads, rel_extent] bias tensor in memory.
    """
    q_blk = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // NUM_KV_GROUPS

    q_start = q_blk * BLOCK_Q
    q_offs = q_start + tl.arange(0, BLOCK_Q)
    q_mask = q_offs < q_len
    d = tl.arange(0, HEAD_DIM)
    dr = tl.arange(0, D_REL)

    q_tile = tl.load(q_ptr + head * q_stride_h + q_offs[:, None] * q_stride_s + d[None, :],
                     mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
    rel_tile = tl.load(rel_ptr + q_offs[:, None] * rel_stride_s + head * rel_stride_h + dr[None, :],
                       mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.load(sinks_ptr + q_offs * NUM_HEADS + head, mask=q_mask, other=-float("inf")).to(tl.float32)
    l_i = tl.full((BLOCK_Q,), 1.0, tl.float32)
    acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)

    k_head_base = kv_head * k_stride_h
    v_head_base = kv_head * v_stride_h
    kv_base = tl.arange(0, BLOCK_KV)
    # Gather index into the per-tile bias window: dist - window_start = i - j + BLOCK_KV - 1.
    band = tl.arange(0, BLOCK_Q)[:, None] - kv_base[None, :] + (BLOCK_KV - 1)
    w_offs = tl.arange(0, WINDOW)

    pos_offset = kv_len - q_len
    max_q = tl.minimum(q_start + BLOCK_Q - 1, q_len - 1)
    k_limit = tl.minimum(kv_len, pos_offset + max_q + 1)
    if SLIDING_WINDOW > 0:
        min_k = tl.maximum(0, pos_offset + q_start - SLIDING_WINDOW + 1)
        k_start = (min_k // BLOCK_KV) * BLOCK_KV
    else:
        k_start = 0

    while k_start < k_limit:
        kv_offs = k_start + kv_base
        kv_mask = kv_offs < kv_len
        k_tile = tl.load(k_ptr + k_head_base + kv_offs[:, None] * k_stride_s + d[None, :],
                         mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scaling
        dist = pos_offset + q_offs[:, None] - kv_offs[None, :]
        if SLIDING_WINDOW > 0:
            causal_ok = q_mask[:, None] & kv_mask[None, :] & (dist >= 0) & (dist < SLIDING_WINDOW)
        else:
            causal_ok = q_mask[:, None] & kv_mask[None, :] & (dist >= 0)

        # Smallest distance in this tile is (pos_offset + q_start) - (k_start + BLOCK_KV - 1).
        win_start = pos_offset + q_start - k_start - (BLOCK_KV - 1)
        if win_start < REL_EXTENT:
            cols = win_start + w_offs
            proj = tl.load(proj_ptr + dr[:, None] * REL_EXTENT + cols[None, :],
                           mask=(cols[None, :] >= 0) & (cols[None, :] < REL_EXTENT), other=0.0).to(tl.bfloat16)
            window_bias = tl.dot(rel_tile, proj).to(tl.bfloat16).to(tl.float32)
            bias = tl.gather(window_bias, band, axis=1)
            scores += tl.where(causal_ok & (dist < REL_EXTENT), bias, 0.0)
        scores = tl.where(causal_ok, scores, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_tile = tl.load(v_ptr + v_head_base + kv_offs[:, None] * v_stride_s + d[None, :],
                         mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
        m_i = m_new
        k_start += BLOCK_KV

    attn_out = (acc / l_i[:, None]).to(tl.bfloat16).to(tl.float32)
    offs = q_offs[:, None] * (NUM_HEADS * HEAD_DIM) + head * HEAD_DIM + d[None, :]
    gate = tl.load(gate_ptr + offs, mask=q_mask[:, None], other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (attn_out * tl.sigmoid(gate)).to(tl.bfloat16), mask=q_mask[:, None])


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
    block_q: int = 64,
    block_kv: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Prefill attention taking per-token relative states [1, Q, H, d_rel] and proj [d_rel, rel_extent]."""
    _, num_heads, q_len, head_dim = query.shape
    kv_len = key.shape[2]
    rel_c = rel_states.contiguous()
    proj_c = rel_proj.contiguous()
    sinks_c = sinks.contiguous()
    gate_c = gate.contiguous()
    out = torch.empty((1, q_len, num_heads * head_dim), device=query.device, dtype=query.dtype)
    _prefill_attn_relbias_kernel[(triton.cdiv(q_len, block_q), num_heads)](
        query, key, value, rel_c, proj_c, sinks_c, gate_c, out,
        q_len, kv_len, scaling,
        query.stride(1), query.stride(2),
        key.stride(1), key.stride(2),
        value.stride(1), value.stride(2),
        rel_c.stride(1), rel_c.stride(2),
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

                q_states = self.q_proj.norm(q_raw.view(1, q_len, self.num_heads, self.head_dim), pos_ids).transpose(1, 2)
                k_conv = self.k_proj.sconv(k_raw, k_in, cache=cache, conv_mask=None, cache_offset=cache_offset, **kwargs)
                k_states = self.k_proj.norm(k_conv.view(1, q_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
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
                        )
                    else:
                        gated = decode_attention_gated(
                            q_states, k_states, v_states, rel_logits, relative_distance, sinks, gate_raw,
                            self.scaling, self.num_key_value_groups, self.rel_extent,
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
                q_states = self.q_proj.norm(q_raw.view(1, q_len, self.num_heads, self.head_dim), pos_ids).transpose(1, 2)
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
                        )
                    else:
                        gated = decode_attention_gated(
                            q_states, k_states, v_states, rel_logits, relative_distance, sinks, gate_raw,
                            self.scaling, self.num_key_value_groups, self.rel_extent,
                        )
                else:
                    gated = prefill_attention_relbias(
                        q_states, k_states, v_states, rel_states, self.relative_position_bias.proj, sinks, gate_raw,
                        self.scaling, self.num_key_value_groups, self.rel_extent, self.sliding_window or 0,
                        block_q=32, block_kv=32, num_warps=4, num_stages=3,
                    )
                return self.o_proj.linear(gated), None

            module.forward = types.MethodType(full_forward, module)
