"""Native DFlash 2 block-diffusion speculative decoding engine for Inkling 2 Mini.

Implements the incoai/Inkling-2-Mini-DFlash2 architecture (Apache-2.0):
  - 5-layer bidirectional sliding-window (2048) Qwen3-style drafter (32 Q / 8 KV heads, head_dim=128, SwiGLU 6912)
  - 2-tap group-16 dynamic causal convolutions wrapping attention and MLP sublayers
  - Target hidden-state feature fusion from 4 visits ([5, 23, 41, 48] -> fc -> hidden_norm -> K/V ring cache)
  - Rank-256 bilinear candidate path selector over top-16 target-head candidates with post-correction logit softcapping
  - Full CUDA Graph capture of both draft_block (5L + FP8 screening lm_head + fused greedy selector) and step ingest
  - Mathematically lossless greedy and stochastic (temperature + top_p) speculative verification
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    safe_open = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _tl_libdevice
    _HAS_TRITON = _HAS_TORCH
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _dflash2_conv2_kernel(
        x_ptr, dyn_ptr, base_ptr, out_ptr, res_ptr,
        T: tl.constexpr,
        H: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        GROUPS: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused 2-tap group-wise dynamic causal conv (+ optional residual add) for a small draft block."""
        t = tl.program_id(0)
        c = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = c < H
        g = c // GROUP_SIZE

        x0 = tl.load(x_ptr + t * H + c, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(base_ptr + c, mask=mask, other=0.0).to(tl.float32)
        d0 = tl.load(dyn_ptr + (t * 2) * GROUPS + g, mask=mask, other=0.0).to(tl.float32)
        acc = (b0 + d0) * x0

        if t > 0:
            x1 = tl.load(x_ptr + (t - 1) * H + c, mask=mask, other=0.0).to(tl.float32)
            b1 = tl.load(base_ptr + H + c, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(dyn_ptr + (t * 2 + 1) * GROUPS + g, mask=mask, other=0.0).to(tl.float32)
            acc += (b1 + d1) * x1

        if ADD_RESIDUAL:
            acc += tl.load(res_ptr + t * H + c, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + t * H + c, acc, mask=mask)

    @triton.jit
    def _fp8_quant_pad16_kernel(
        x_ptr, out_q_ptr, out_scale_ptr,
        m_val,
        M_PAD: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-CTA per-tensor FP8 E4M3 quantize + zero-pad [m_val, K] -> [M_PAD, K] (runtime m_val, zero recompile)."""
        k_offs = tl.arange(0, BLOCK_K)
        amax = tl.zeros((), dtype=tl.float32)
        for m in tl.static_range(M_PAD):
            if m < m_val:
                for k0 in range(0, K, BLOCK_K):
                    cols = k0 + k_offs
                    mask = cols < K
                    v = tl.load(x_ptr + m * K + cols, mask=mask, other=0.0).to(tl.float32)
                    amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        scale = tl.maximum(amax / 448.0, 1.0e-12)
        inv_scale = 1.0 / scale
        tl.store(out_scale_ptr, scale)

        for m in tl.static_range(M_PAD):
            for k0 in range(0, K, BLOCK_K):
                cols = k0 + k_offs
                mask = cols < K
                if m < m_val:
                    v = tl.load(x_ptr + m * K + cols, mask=mask, other=0.0).to(tl.float32)
                    q = (v * inv_scale).to(tl.float8e4nv)
                else:
                    q = tl.zeros((BLOCK_K,), dtype=tl.float8e4nv)
                tl.store(out_q_ptr + m * K + cols, q, mask=mask)

    @triton.jit
    def _dflash2_rmsnorm_rope_gpu_kernel(
        x_ptr, nw_ptr, inv_freq_ptr, pos0_ptr, out_ptr,
        x_stride_t, x_stride_h,
        out_stride_h, out_stride_t,
        EPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
    ):
        """CUDA-Graph-safe per-head RMSNorm + NeoX half-split RoPE writing [H, T, D] from [T, H, D]."""
        h = tl.program_id(0)
        t = tl.program_id(1)
        pos = (tl.load(pos0_ptr) + t).to(tl.float32)
        d0 = tl.arange(0, HALF_DIM)
        d1 = d0 + HALF_DIM

        base = t * x_stride_t + h * x_stride_h
        x0 = tl.load(x_ptr + base + d0).to(tl.float32)
        x1 = tl.load(x_ptr + base + d1).to(tl.float32)
        ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
        inv = tl.rsqrt(ss * (1.0 / HEAD_DIM) + EPS)
        nw0 = tl.load(nw_ptr + d0).to(tl.float32)
        nw1 = tl.load(nw_ptr + d1).to(tl.float32)
        n0 = x0 * inv * nw0
        n1 = x1 * inv * nw1

        freq = tl.load(inv_freq_ptr + d0).to(tl.float32)
        ang = pos * freq
        cs = tl.cos(ang)
        sn = tl.sin(ang)

        out_base = h * out_stride_h + t * out_stride_t
        tl.store(out_ptr + out_base + d0, n0 * cs - n1 * sn)
        tl.store(out_ptr + out_base + d1, n0 * sn + n1 * cs)

    @triton.jit
    def _dflash2_ring_write_gpu_kernel(
        k_ptr, v_ptr, rk_ptr, rv_ptr, pos0_ptr, n_valid_ptr,
        ks_h, ks_t, vs_t, vs_h,
        rk_h, rk_s, rv_h, rv_s,
        RING_CAP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """CUDA-Graph-safe write of K [H, T, D] and V [T, H, D] into ring [H, RING_CAP, D] for t < n_valid."""
        h = tl.program_id(0)
        t = tl.program_id(1)
        n_valid = tl.load(n_valid_ptr)
        if t >= n_valid:
            return
        pos = tl.load(pos0_ptr).to(tl.int64) + t
        slot = pos & (RING_CAP - 1)
        d = tl.arange(0, HEAD_DIM)
        kv = tl.load(k_ptr + h * ks_h + t * ks_t + d)
        vv = tl.load(v_ptr + t * vs_t + h * vs_h + d)
        tl.store(rk_ptr + h * rk_h + slot * rk_s + d, kv)
        tl.store(rv_ptr + h * rv_h + slot * rv_s + d, vv)

    @triton.jit
    def _dflash2_ring_attn_p1(
        q_ptr, rk_ptr, rv_ptr, meta_ptr,
        part_out_ptr, part_m_ptr, part_l_ptr,
        scaling_log2,
        q_stride_h, q_stride_t,
        rk_stride_h, rk_stride_s,
        rv_stride_h, rv_stride_s,
        NUM_HEADS: tl.constexpr,
        GQA: tl.constexpr,
        B_SIZE: tl.constexpr,
        Q_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        RING_CAP: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_KV: tl.constexpr,
    ):
        """CUDA-Graph-safe bidirectional sliding-window Split-KV Tensor-Core attention on ring KV.

        meta_ptr = [anchor_id, start_pos, c_lo, c_hi].
        For Inkling-2-Mini-DFlash2: GQA=4, B_SIZE=8 -> Q_ROWS = 32 (exact Tensor Core tile, zero padding!).
        Block keys sit at slots (start_pos..start_pos+B_SIZE-1) & (RING_CAP-1) right inside the ring.
        """
        kv_head = tl.program_id(0)
        split_id = tl.program_id(1)
        d = tl.arange(0, HEAD_DIM)
        r = tl.arange(0, Q_ROWS)
        t_row = r % B_SIZE
        g_row = r // B_SIZE
        h_row = kv_head * GQA + g_row

        q_tile = tl.load(q_ptr + h_row[:, None] * q_stride_h + t_row[:, None] * q_stride_t + d[None, :]).to(tl.bfloat16)

        start_pos = tl.load(meta_ptr + 1).to(tl.int64)
        c_lo = tl.load(meta_ptr + 2).to(tl.int64)
        c_hi = tl.load(meta_ptr + 3).to(tl.int64)
        # Keys span [c_lo, start_pos + B_SIZE), with optional empty gap [c_hi, start_pos) masked out.
        k_end = start_pos + B_SIZE
        total_keys = k_end - c_lo

        total_blocks = (total_keys + BLOCK_KV - 1) // BLOCK_KV
        blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        start_blk = split_id * blocks_per_split
        end_blk = tl.minimum(start_blk + blocks_per_split, total_blocks)

        m_i = tl.full((Q_ROWS,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((Q_ROWS,), dtype=tl.float32)
        acc = tl.zeros((Q_ROWS, HEAD_DIM), dtype=tl.float32)

        rk_base = kv_head * rk_stride_h
        rv_base = kv_head * rv_stride_h
        kv_offs_base = tl.arange(0, BLOCK_KV)
        q_pos = start_pos + t_row[:, None]

        blk = start_blk
        while blk < end_blk:
            k_pos = c_lo + blk * BLOCK_KV + kv_offs_base
            in_range = (k_pos < k_end) & ((k_pos < c_hi) | (k_pos >= start_pos))
            kv_slot = k_pos & (RING_CAP - 1)

            k_tile = tl.load(
                rk_ptr + rk_base + kv_slot[:, None] * rk_stride_s + d[None, :],
                mask=in_range[:, None], other=0.0,
            ).to(tl.bfloat16)
            scores = tl.dot(q_tile, tl.trans(k_tile)) * scaling_log2

            dist = q_pos - k_pos[None, :]
            visible = in_range[None, :] & (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW)
            scores = tl.where(visible, scores, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.where(m_i > -float("inf"), tl.exp2(m_i - m_new), 0.0)
            p = tl.where(visible, tl.exp2(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_tile = tl.load(
                rv_ptr + rv_base + kv_slot[:, None] * rv_stride_s + d[None, :],
                mask=in_range[:, None], other=0.0,
            ).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
            m_i = m_new
            blk += 1

        slot_idx = (t_row * NUM_HEADS + h_row) * NUM_SPLITS + split_id
        tl.store(part_m_ptr + slot_idx, m_i)
        tl.store(part_l_ptr + slot_idx, l_i)
        tl.store(part_out_ptr + slot_idx[:, None] * HEAD_DIM + d[None, :], acc)

    @triton.jit
    def _dflash2_ring_attn_p2(
        part_out_ptr, part_m_ptr, part_l_ptr, out_ptr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """Merge Split-KV partials into out [B_SIZE, NUM_HEADS * HEAD_DIM]."""
        row = tl.program_id(0)
        d = tl.arange(0, HEAD_DIM)
        s = tl.arange(0, NUM_SPLITS)
        base = row * NUM_SPLITS
        m_s = tl.load(part_m_ptr + base + s)
        l_s = tl.load(part_l_ptr + base + s)
        m_max = tl.max(m_s, axis=0)
        w_s = tl.where(l_s > 0.0, tl.exp2(m_s - m_max), 0.0)
        l_tot = tl.sum(w_s * l_s, axis=0)
        po = tl.load(part_out_ptr + (base + s[:, None]) * HEAD_DIM + d[None, :])
        acc = tl.sum(tl.where(l_s[:, None] > 0.0, w_s[:, None] * po, 0.0), axis=0)
        out = tl.where(l_tot > 0.0, acc / l_tot, 0.0)
        tl.store(out_ptr + row * HEAD_DIM + d, out)

    @triton.jit
    def _dflash2_select_greedy_kernel(
        unary_ptr, cand_ptr, g_ptr, pred_ptr, succ_ptr, out_tokens_ptr,
        anchor_id_ptr,
        GAMMA: tl.constexpr,
        TOP_K: tl.constexpr,
        RANK: tl.constexpr,
        SOFTCAP: tl.constexpr,
        AFTER_CORRECTION: tl.constexpr,
    ):
        """Single-CTA CUDA-Graph-safe 7-step greedy rank-256 bilinear candidate path selector."""
        k_idx = tl.arange(0, TOP_K)
        r_idx = tl.arange(0, RANK)
        prev = tl.load(anchor_id_ptr).to(tl.int64)
        for d in tl.static_range(GAMMA):
            pred_v = tl.load(pred_ptr + prev * RANK + r_idx).to(tl.float32)
            g_v = tl.load(g_ptr + d * RANK + r_idx).to(tl.float32)
            pg = pred_v * g_v

            cands = tl.load(cand_ptr + d * TOP_K + k_idx).to(tl.int64)
            u_val = tl.load(unary_ptr + d * TOP_K + k_idx).to(tl.float32)
            succ_m = tl.load(succ_ptr + cands[:, None] * RANK + r_idx[None, :]).to(tl.float32)
            scores = u_val + tl.sum(succ_m * pg[None, :], axis=1)
            if AFTER_CORRECTION and SOFTCAP > 0.0:
                scores = SOFTCAP * _tl_libdevice.tanh(scores / SOFTCAP)
            best_k = tl.argmax(scores, axis=0)
            prev = tl.sum(tl.where(k_idx == best_k, cands, 0), axis=0)
            tl.store(out_tokens_ptr + d, prev)


@dataclass(frozen=True)
class DFlash2Config:
    hidden_size: int = 2304
    intermediate_size: int = 6912
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    sliding_window: int = 2048
    vocab_size: int = 201024
    block_size: int = 8
    mask_token_id: int = 200056
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    final_logit_softcapping: float = 30.0
    selector_softcap_mode: str = "after_correction"
    target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0

    @classmethod
    def from_dict(cls, data: dict) -> "DFlash2Config":
        if not isinstance(data, dict):
            raise ValueError("DFlash2 config must be a JSON object.")
        df = data.get("dflash_config") or {}
        if not isinstance(df, dict):
            raise ValueError("dflash_config must be a JSON object.")
        rope_params = data.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", data.get("rope_theta", 10000.0)))
        target_ids = tuple(int(v) for v in df.get("target_layer_ids", (5, 23, 41, 48)))
        if len(target_ids) == 0:
            raise ValueError("dflash_config.target_layer_ids must be non-empty.")
        mode = str(df.get("selector_softcap_mode", "after_correction"))
        if mode not in ("after_correction", "before_correction"):
            raise ValueError(f"Unsupported selector_softcap_mode: {mode!r}")
        block_size = int(df.get("block_size", 8))
        if block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {block_size}.")
        hidden_size = int(data.get("hidden_size", 2304))
        conv_group_size = int(df.get("conv_group_size", 16))
        if conv_group_size <= 0 or hidden_size % conv_group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by conv_group_size ({conv_group_size}).")
        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(data.get("intermediate_size", 6912)),
            num_hidden_layers=int(data.get("num_hidden_layers", 5)),
            num_attention_heads=int(data.get("num_attention_heads", 32)),
            num_key_value_heads=int(data.get("num_key_value_heads", 8)),
            head_dim=int(data.get("head_dim", 128)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            sliding_window=int(data.get("sliding_window", 2048)),
            vocab_size=int(data.get("vocab_size", 201024)),
            block_size=block_size,
            mask_token_id=int(df.get("mask_token_id", 200056)),
            conv_kernel_size=int(df.get("conv_kernel_size", 2)),
            conv_group_size=conv_group_size,
            selector_rank=int(df.get("selector_rank", 256)),
            selector_top_k=int(df.get("selector_top_k", 16)),
            final_logit_softcapping=float(df.get("final_logit_softcapping", 30.0)),
            selector_softcap_mode=mode,
            target_layer_ids=target_ids,
            input_embedding_scale=float(df.get("input_embedding_scale", 1.0)),
            output_multiplier=float(df.get("output_multiplier", 1.0)),
        )


def resolve_dflash2_path(model_path: str | Path | None = None, explicit_path: str | Path | None = None) -> tuple[Path, Path] | None:
    """Locate (config_path, weights_path) for Inkling-2-Mini-DFlash2, or return None if disabled/not found."""
    flag = os.environ.get("INKLING_DFLASH2", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return None

    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("INKLING_DFLASH2_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    if model_path:
        mp = Path(model_path)
        base_dir = mp if mp.is_dir() else mp.parent
        candidates.extend([
            base_dir / "Inkling-2-Mini-DFlash2",
            base_dir.parent / "Inkling-2-Mini-DFlash2",
            base_dir / "dflash2.safetensors",
        ])
    models_dir = Path(os.environ.get("INKLING_MODELS_DIR", str(Path.home() / "models")))
    candidates.append(models_dir / "Inkling-2-Mini-DFlash2")

    for cand in candidates:
        if cand.is_dir():
            cfg = cand / "config.json"
            for wname in ("model.safetensors", "dflash2.safetensors"):
                wp = cand / wname
                if cfg.is_file() and wp.is_file():
                    return cfg, wp
        elif cand.is_file() and cand.suffix == ".safetensors":
            cfg = cand.parent / "config.json"
            if cfg.is_file():
                return cfg, cand
    return None


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply NeoX half-split RoPE to x [B, H, T, D] with cos/sin [1, 1, T, D//2]."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.cat((out0, out1), dim=-1)


def grouped_dynamic_causal_conv(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """2-tap (or K-tap) group-wise dynamic causal convolution along the block sequence dimension."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    k_size = base.shape[0]
    if _HAS_TRITON and hidden.is_cuda and batch == 1 and k_size == 2:
        x_c = hidden.contiguous()
        d_c = dynamic.contiguous()
        b_c = base.contiguous()
        out = torch.empty_like(x_c)
        add_res = residual is not None
        res_c = residual.contiguous() if add_res else x_c
        block_h = 256
        _dflash2_conv2_kernel[(length, triton.cdiv(hidden_size, block_h))](
            x_c, d_c, b_c, out, res_c,
            T=length, H=hidden_size, GROUP_SIZE=group_size, GROUPS=groups,
            ADD_RESIDUAL=add_res, BLOCK_H=block_h, num_warps=4,
        )
        return out

    blocks = hidden.view(batch, length, groups, group_size)
    dyn = dynamic.view(batch, length, k_size, groups, 1)
    base_g = base.to(hidden.dtype).view(k_size, 1, 1, groups, group_size)

    out = (base_g[0] + dyn[:, :, 0]) * blocks
    for offset in range(1, k_size):
        if offset < length:
            shifted = F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            out = out + (base_g[offset] + dyn[:, :, offset]) * shifted
    out = out.view(batch, length, hidden_size)
    return out + residual if residual is not None else out


def apply_logit_softcap(scores: torch.Tensor, cap: float) -> torch.Tensor:
    if cap > 0.0:
        return cap * torch.tanh(scores / cap)
    return scores


def sampling_probs(logits: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    """Compute FP32 probability distribution with temperature scaling and optional top-p nucleus filtering."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0 for sampling_probs.")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1].")
    scaled = logits.float() / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        keep = (sorted_probs.cumsum(dim=-1) - sorted_probs) < top_p
        keep[..., 0] = True
        filtered = sorted_probs * keep
        probs = torch.zeros_like(probs).scatter(-1, order, filtered)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(probs.dtype).tiny)
    return probs


def verify_speculative_block(
    draft_tokens: torch.Tensor,
    target_logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    draft_candidates: torch.Tensor | None = None,
    draft_probs: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """Losslessly verify a block of gamma draft tokens against target_logits [gamma + 1, V].

    Returns (accepted_count, bonus_token_id) where 0 <= accepted_count <= gamma.
    """
    draft_1d = draft_tokens.reshape(-1)
    gamma = int(draft_1d.shape[0])
    if target_logits.ndim != 2 or target_logits.shape[0] != gamma + 1:
        raise ValueError(f"Expected target_logits shape [{gamma + 1}, V], got {tuple(target_logits.shape)}.")

    if temperature <= 0.0:
        posterior = torch.argmax(target_logits, dim=-1)
        matches = (draft_1d == posterior[:gamma]).to(torch.int32)
        accepted = int(matches.cumprod(dim=0).sum().item())
        bonus = int(posterior[accepted].item())
        return accepted, bonus

    target_probs = sampling_probs(target_logits, temperature=temperature, top_p=top_p)
    p = target_probs[:gamma].gather(-1, draft_1d.unsqueeze(-1)).squeeze(-1)

    if draft_probs is None:
        raise ValueError("draft_probs must be provided for stochastic speculative verification (temperature > 0).")
    if draft_candidates is not None:
        q = (draft_probs * (draft_candidates == draft_1d.unsqueeze(-1))).sum(dim=-1)
    else:
        q = draft_probs.gather(-1, draft_1d.unsqueeze(-1)).squeeze(-1)

    u = torch.rand(q.shape, device=q.device, dtype=q.dtype, generator=generator)
    accepted = int((u * q < p).to(torch.int32).cumprod(dim=0).sum().item())

    if accepted == gamma:
        bonus = int(torch.multinomial(target_probs[gamma], 1, generator=generator).item())
        return accepted, bonus

    residual = target_probs[accepted].clone()
    if draft_candidates is not None:
        residual.scatter_add_(0, draft_candidates[accepted].to(torch.long), -draft_probs[accepted].to(residual.dtype))
    else:
        residual.sub_(draft_probs[accepted].to(residual.dtype))
    residual.clamp_min_(0.0)
    total = residual.sum()
    if total > 0.0:
        residual = residual / total
    else:
        residual = target_probs[accepted]
    bonus = int(torch.multinomial(residual, 1, generator=generator).item())
    return accepted, bonus


def _inference_mode(fn):
    return torch.inference_mode()(fn) if _HAS_TORCH else fn


def _quantize_weight_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight to column-major [K, N] FP8 E4M3 + 1-element FP32 scale for torch._scaled_mm."""
    scale = (w.abs().amax().float() / 448.0).clamp_min(1e-12).reshape(1)
    wq_t = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t()
    return wq_t, scale


_NN_MODULE = nn.Module if _HAS_TORCH else object


class _DFlash2LayerWeights(_NN_MODULE):
    """Lightweight weight container for one DFlash 2 transformer layer with fused QKV/MLP projections."""

    def __init__(self, cfg: DFlash2Config, device: torch.device, dtype: torch.dtype):
        super().__init__()
        h = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        ff = cfg.intermediate_size
        dyn_dim = 2 * cfg.conv_kernel_size * (h // cfg.conv_group_size)

        self.input_layernorm = nn.Parameter(torch.empty(h, device=device, dtype=dtype), requires_grad=False)
        self.post_attention_layernorm = nn.Parameter(torch.empty(h, device=device, dtype=dtype), requires_grad=False)
        self.attn_conv_base = nn.Parameter(torch.empty((2, cfg.conv_kernel_size, h), device=device, dtype=dtype), requires_grad=False)
        self.attn_conv_proj = nn.Parameter(torch.empty((dyn_dim, h), device=device, dtype=dtype), requires_grad=False)
        self.mlp_conv_base = nn.Parameter(torch.empty((2, cfg.conv_kernel_size, h), device=device, dtype=dtype), requires_grad=False)
        self.mlp_conv_proj = nn.Parameter(torch.empty((dyn_dim, h), device=device, dtype=dtype), requires_grad=False)

        self.q_proj = nn.Parameter(torch.empty((q_dim, h), device=device, dtype=dtype), requires_grad=False)
        self.kv_proj = nn.Parameter(torch.empty((2 * kv_dim, h), device=device, dtype=dtype), requires_grad=False)
        self.o_proj = nn.Parameter(torch.empty((h, q_dim), device=device, dtype=dtype), requires_grad=False)
        self.q_norm = nn.Parameter(torch.empty(cfg.head_dim, device=device, dtype=dtype), requires_grad=False)
        self.k_norm = nn.Parameter(torch.empty(cfg.head_dim, device=device, dtype=dtype), requires_grad=False)

        self.gate_up_proj = nn.Parameter(torch.empty((2 * ff, h), device=device, dtype=dtype), requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty((h, ff), device=device, dtype=dtype), requires_grad=False)

        self.q_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self.kv_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self.o_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self.gu_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self.dn_fp8: tuple[torch.Tensor, torch.Tensor] | None = None


class DFlash2Drafter(_NN_MODULE):
    """Self-contained DFlash 2 block-diffusion drafter with CUDA-Graphed ring attention & step ingest."""

    def __init__(self, cfg: DFlash2Config, device: str | Any = "cuda", dtype: Any = None):
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch and safetensors are required to instantiate DFlash2Drafter.")
        if dtype is None:
            dtype = torch.bfloat16
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype

        n_targets = len(cfg.target_layer_ids)
        h = cfg.hidden_size
        self.fc = nn.Parameter(torch.empty((h, n_targets * h), device=self.device, dtype=dtype), requires_grad=False)
        self.hidden_norm = nn.Parameter(torch.empty(h, device=self.device, dtype=dtype), requires_grad=False)
        self.norm = nn.Parameter(torch.empty(h, device=self.device, dtype=dtype), requires_grad=False)

        self.sel_hidden_proj = nn.Parameter(torch.empty((cfg.selector_rank, h), device=self.device, dtype=dtype), requires_grad=False)
        self.sel_pred_codebook = nn.Parameter(torch.empty((cfg.vocab_size, cfg.selector_rank), device=self.device, dtype=dtype), requires_grad=False)
        self.sel_succ_codebook = nn.Parameter(torch.empty((cfg.vocab_size, cfg.selector_rank), device=self.device, dtype=dtype), requires_grad=False)

        self.layers = nn.ModuleList([_DFlash2LayerWeights(cfg, self.device, dtype) for _ in range(cfg.num_hidden_layers)])

        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=self.device, dtype=torch.float32) / cfg.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Double sliding window for ring capacity (4096 for W=2048) so temporary block K/V slots at
        # (start_pos..start_pos+7) & (ring_cap-1) NEVER collide with live context slots [c_lo..c_hi-1]!
        self.ring_cap = 1 << (max(cfg.sliding_window, 16) * 2 - 1).bit_length()
        self.ctx_k = torch.zeros(
            (cfg.num_hidden_layers, 1, cfg.num_key_value_heads, self.ring_cap, cfg.head_dim),
            device=self.device, dtype=dtype,
        )
        self.ctx_v = torch.zeros(
            (cfg.num_hidden_layers, 1, cfg.num_key_value_heads, self.ring_cap, cfg.head_dim),
            device=self.device, dtype=dtype,
        )
        self.ctx_lo = 0
        self.ctx_hi = 0
        self._mask_embed_cache: tuple[int, torch.Tensor] | None = None

        # Optional FP8 E4M3 fast-path caches
        self._fp8_ready = False
        self._fc_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self._lm_head_fp8: tuple[int, int, torch.Tensor, torch.Tensor] | None = None
        self._fp8_act_bufs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._anchor_t_gpu = torch.zeros((1, 1), device=self.device, dtype=torch.long)

        # CUDA Graph state for draft backbone + FP8 lm_head + top-16 (shared by BOTH greedy & stochastic!).
        self._draft_graph: torch.cuda.CUDAGraph | None = None
        self._draft_graph_key: tuple[int, int, int] | None = None
        self._draft_meta_gpu: torch.Tensor | None = None
        self._draft_meta_cpu: torch.Tensor | None = None
        self._draft_out_unary: torch.Tensor | None = None
        self._draft_out_cands: torch.Tensor | None = None
        self._draft_out_gproj: torch.Tensor | None = None
        self._draft_out_tokens: torch.Tensor | None = None
        self._draft_attn_scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._draft_bsize_gpu: torch.Tensor | None = None

        self._ingest_graph: torch.cuda.CUDAGraph | None = None
        self._ingest_taps_gpu: torch.Tensor | None = None
        self._ingest_meta_gpu: torch.Tensor | None = None
        self._ingest_meta_cpu: torch.Tensor | None = None

    @classmethod
    def from_pretrained(
        cls,
        config_path: str | Path,
        weights_path: str | Path,
        device: str | Any = "cuda",
        dtype: Any = None,
    ) -> "DFlash2Drafter":
        cfg_file = Path(config_path)
        w_file = Path(weights_path)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"DFlash2 config not found: {cfg_file}")
        if not w_file.is_file():
            raise FileNotFoundError(f"DFlash2 weights not found: {w_file}")
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg = DFlash2Config.from_dict(cfg_data)
        drafter = cls(cfg, device=device, dtype=dtype)
        drafter._load_safetensors(w_file)
        drafter.eval()
        drafter._maybe_enable_fp8()
        return drafter

    def _maybe_enable_fp8(self):
        """Pre-quantize draft backbone linear weights to FP8 E4M3 on SM >= 8.9 GPUs (~1.8x faster draft)."""
        if not (_HAS_TRITON and self.device.type == "cuda" and torch.cuda.is_available()):
            return
        if os.environ.get("INKLING_DFLASH2_FP8", "1").strip().lower() in ("0", "false", "off"):
            return
        major, minor = torch.cuda.get_device_capability(self.device)
        if (major, minor) < (8, 9):
            return
        try:
            self._fc_fp8 = _quantize_weight_fp8(self.fc)
            for layer in self.layers:
                layer.q_fp8 = _quantize_weight_fp8(layer.q_proj)
                layer.kv_fp8 = _quantize_weight_fp8(layer.kv_proj)
                layer.o_fp8 = _quantize_weight_fp8(layer.o_proj)
                layer.gu_fp8 = _quantize_weight_fp8(layer.gate_up_proj)
                layer.dn_fp8 = _quantize_weight_fp8(layer.down_proj)
            self._fp8_ready = True
        except Exception:
            self._fp8_ready = False

    def _get_lm_head_fp8(self, target_lm_head_weight: torch.Tensor, valid_vocab_size: int | None):
        if not self._fp8_ready:
            return None
        actual_v = int(target_lm_head_weight.shape[0])
        v_lim = min(actual_v, int(valid_vocab_size)) if valid_vocab_size is not None else actual_v
        if v_lim <= 0:
            return None
        key = (target_lm_head_weight.data_ptr(), v_lim)
        if self._lm_head_fp8 is not None and self._lm_head_fp8[0] == key[0] and self._lm_head_fp8[1] == key[1]:
            return self._lm_head_fp8[2], self._lm_head_fp8[3], v_lim
        v_pad = ((v_lim + 15) // 16) * 16
        w_slice = target_lm_head_weight[:v_lim]
        if v_pad > v_lim:
            w_padded = torch.zeros((v_pad, w_slice.shape[1]), device=w_slice.device, dtype=w_slice.dtype)
            w_padded[:v_lim].copy_(w_slice)
            wq_t, sc = _quantize_weight_fp8(w_padded)
        else:
            wq_t, sc = _quantize_weight_fp8(w_slice)
        self._lm_head_fp8 = (key[0], key[1], wq_t, sc)
        return wq_t, sc, v_lim

    def _fp8_linear(self, x: torch.Tensor, wq_t: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        """Fast FP8 E4M3 matmul for small M (<=16) using preallocated padded buffer + single Triton quant kernel."""
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        x2d = x.reshape(-1, k).contiguous()
        m = int(x2d.shape[0])
        m_pad = ((m + 15) // 16) * 16
        buf = self._fp8_act_bufs.get((m_pad, k))
        if buf is None:
            buf = (
                torch.empty((m_pad, k), device=self.device, dtype=torch.float8_e4m3fn),
                torch.empty((1,), device=self.device, dtype=torch.float32),
            )
            self._fp8_act_bufs[(m_pad, k)] = buf
        xq, xs = buf
        _fp8_quant_pad16_kernel[(1,)](x2d, xq, xs, m, M_PAD=m_pad, K=k, BLOCK_K=1024, num_warps=4)
        out = torch._scaled_mm(xq, wq_t, scale_a=xs, scale_b=w_scale, out_dtype=self.dtype)[:m]
        return out.view(*orig_shape, out.shape[-1])

    def _load_safetensors(self, weights_path: Path):
        dev = self.device
        dt = self.dtype
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())

            def req(name: str) -> torch.Tensor:
                if name not in keys:
                    raise KeyError(f"Missing required DFlash2 tensor: {name}")
                return f.get_tensor(name).to(device=dev, dtype=dt)

            self.fc.data.copy_(req("fc.weight"))
            self.hidden_norm.data.copy_(req("hidden_norm.weight"))
            self.norm.data.copy_(req("norm.weight"))
            self.sel_hidden_proj.data.copy_(req("candidate_selector.hidden_projection.weight"))

            pred_key = "candidate_selector.predecessor_codebook"
            if pred_key not in keys and f"{pred_key}.weight" in keys:
                pred_key = f"{pred_key}.weight"
            succ_key = "candidate_selector.successor_codebook"
            if succ_key not in keys and f"{succ_key}.weight" in keys:
                succ_key = f"{succ_key}.weight"
            self.sel_pred_codebook.data.copy_(req(pred_key))
            self.sel_succ_codebook.data.copy_(req(succ_key))

            kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim
            ff = self.cfg.intermediate_size
            for idx, layer in enumerate(self.layers):
                p = f"layers.{idx}."
                layer.input_layernorm.data.copy_(req(p + "input_layernorm.weight"))
                layer.post_attention_layernorm.data.copy_(req(p + "post_attention_layernorm.weight"))
                layer.attn_conv_base.data.copy_(req(p + "attention_conv.base_kernel"))
                layer.attn_conv_proj.data.copy_(req(p + "attention_conv.kernel_projection.weight"))
                layer.mlp_conv_base.data.copy_(req(p + "mlp_conv.base_kernel"))
                layer.mlp_conv_proj.data.copy_(req(p + "mlp_conv.kernel_projection.weight"))
                layer.q_proj.data.copy_(req(p + "self_attn.q_proj.weight"))
                layer.kv_proj.data[:kv_dim].copy_(req(p + "self_attn.k_proj.weight"))
                layer.kv_proj.data[kv_dim:].copy_(req(p + "self_attn.v_proj.weight"))
                layer.o_proj.data.copy_(req(p + "self_attn.o_proj.weight"))
                layer.q_norm.data.copy_(req(p + "self_attn.q_norm.weight"))
                layer.k_norm.data.copy_(req(p + "self_attn.k_norm.weight"))
                layer.gate_up_proj.data[:ff].copy_(req(p + "mlp.gate_proj.weight"))
                layer.gate_up_proj.data[ff:].copy_(req(p + "mlp.up_proj.weight"))
                layer.down_proj.data.copy_(req(p + "mlp.down_proj.weight"))

    def reset(self):
        """Reset sliding-window context bounds for a new generation sequence."""
        self.ctx_lo = 0
        self.ctx_hi = 0

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = positions.to(dtype=torch.float32, device=self.device).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        cos = torch.cos(angles).to(self.dtype).view(1, 1, -1, self.inv_freq.shape[0])
        sin = torch.sin(angles).to(self.dtype).view(1, 1, -1, self.inv_freq.shape[0])
        return cos, sin

    def _run_ingest_graph_body(self):
        cfg = self.cfg
        b = cfg.block_size
        pos0_gpu = self._ingest_meta_gpu[0:1]
        n_valid_gpu = self._ingest_meta_gpu[1:2]
        # taps_gpu is [4, 1, B, H] -> concat along H -> [1, B, 4*H]
        concat = self._ingest_taps_gpu.permute(1, 2, 0, 3).reshape(1, b, len(cfg.target_layer_ids) * cfg.hidden_size)
        if self._fp8_ready and self._fc_fp8 is not None:
            ctx = _rms_norm(self._fp8_linear(concat, self._fc_fp8[0], self._fc_fp8[1]), self.hidden_norm, cfg.rms_norm_eps)
        else:
            ctx = _rms_norm(F.linear(concat, self.fc), self.hidden_norm, cfg.rms_norm_eps)

        kv_heads = cfg.num_key_value_heads
        head_dim = cfg.head_dim
        kv_dim = kv_heads * head_dim
        k_tmp = torch.empty((kv_heads, b, head_dim), device=self.device, dtype=self.dtype)

        for idx, layer in enumerate(self.layers):
            if self._fp8_ready and layer.kv_fp8 is not None:
                kv = self._fp8_linear(ctx, layer.kv_fp8[0], layer.kv_fp8[1])
            else:
                kv = F.linear(ctx, layer.kv_proj)
            k_raw = kv[0, :, :kv_dim].view(b, kv_heads, head_dim)
            v_raw = kv[0, :, kv_dim:].view(b, kv_heads, head_dim)
            _dflash2_rmsnorm_rope_gpu_kernel[(kv_heads, b)](
                k_raw, layer.k_norm, self.inv_freq, pos0_gpu, k_tmp,
                k_raw.stride(0), k_raw.stride(1),
                k_tmp.stride(0), k_tmp.stride(1),
                EPS=cfg.rms_norm_eps, HEAD_DIM=head_dim, HALF_DIM=head_dim // 2, num_warps=4,
            )
            rk = self.ctx_k[idx, 0]
            rv = self.ctx_v[idx, 0]
            _dflash2_ring_write_gpu_kernel[(kv_heads, b)](
                k_tmp, v_raw, rk, rv, pos0_gpu, n_valid_gpu,
                k_tmp.stride(0), k_tmp.stride(1), v_raw.stride(0), v_raw.stride(1),
                rk.stride(0), rk.stride(1), rv.stride(0), rv.stride(1),
                RING_CAP=self.ring_cap, HEAD_DIM=head_dim, num_warps=4,
            )

    def _ensure_ingest_graph(self):
        if self._ingest_graph is not None or not (_HAS_TRITON and self.device.type == "cuda"):
            return
        cfg = self.cfg
        self._ingest_taps_gpu = torch.zeros(
            (len(cfg.target_layer_ids), 1, cfg.block_size, cfg.hidden_size),
            device=self.device, dtype=self.dtype,
        )
        self._ingest_meta_gpu = torch.zeros((2,), device=self.device, dtype=torch.long)
        self._ingest_meta_cpu = torch.zeros((2,), dtype=torch.long, pin_memory=True)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._ingest_meta_gpu[0] = 0
            self._ingest_meta_gpu[1] = 1
            for _ in range(2):
                self._run_ingest_graph_body()
        torch.cuda.current_stream().wait_stream(side)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_ingest_graph_body()
        self._ingest_graph = g

    @_inference_mode
    def ingest_step(self, full_taps_gpu: torch.Tensor, start_pos: int, num_valid: int):
        """CUDA-Graphed ingest of `num_valid` (1..block_size) tokens directly from verify_taps_gpu [4, 1, B, H]."""
        if num_valid <= 0:
            return
        if _HAS_TRITON and self.device.type == "cuda" and full_taps_gpu.is_cuda and full_taps_gpu.shape[2] == self.cfg.block_size:
            self._ensure_ingest_graph()
            if self._ingest_graph is not None:
                self._ingest_taps_gpu.copy_(full_taps_gpu)
                self._ingest_meta_cpu[0] = int(start_pos)
                self._ingest_meta_cpu[1] = int(num_valid)
                self._ingest_meta_gpu.copy_(self._ingest_meta_cpu, non_blocking=True)
                self._ingest_graph.replay()
                if self.ctx_hi == 0 or start_pos != self.ctx_hi:
                    self.ctx_lo = start_pos
                self.ctx_hi = start_pos + num_valid
                self.ctx_lo = max(self.ctx_lo, self.ctx_hi - self.cfg.sliding_window)
                return
        self.ingest_context(full_taps_gpu[:, :, :num_valid, :], start_pos=start_pos)

    @_inference_mode
    def ingest_context(self, taps: list[torch.Tensor] | torch.Tensor, start_pos: int):
        """Project target hidden-state taps and write their per-layer K/V into the sliding-window ring."""
        if isinstance(taps, torch.Tensor):
            parts = [taps[i] for i in range(taps.shape[0])]
        else:
            parts = list(taps)
        if len(parts) != len(self.cfg.target_layer_ids):
            raise ValueError(f"Expected {len(self.cfg.target_layer_ids)} tap tensors, got {len(parts)}.")
        n = int(parts[0].shape[1])
        if n <= 0:
            return

        win = self.cfg.sliding_window
        if n > win:
            drop = n - win
            parts = [p[:, drop:, :] for p in parts]
            start_pos += drop
            n = win

        concat = torch.cat(parts, dim=-1).to(device=self.device, dtype=self.dtype)
        ctx = _rms_norm(F.linear(concat, self.fc), self.hidden_norm, self.cfg.rms_norm_eps)

        positions = torch.arange(start_pos, start_pos + n, device=self.device, dtype=torch.long)
        cos, sin = self._rope_cos_sin(positions)
        kv_heads = self.cfg.num_key_value_heads
        head_dim = self.cfg.head_dim
        kv_dim = kv_heads * head_dim

        first_slot = start_pos % self.ring_cap
        first_chunk = min(n, self.ring_cap - first_slot)
        rem = n - first_chunk

        for idx, layer in enumerate(self.layers):
            kv = F.linear(ctx, layer.kv_proj)
            k = kv[..., :kv_dim].view(1, n, kv_heads, head_dim)
            v = kv[..., kv_dim:].view(1, n, kv_heads, head_dim).transpose(1, 2)
            k = _rms_norm(k, layer.k_norm, self.cfg.rms_norm_eps).transpose(1, 2)
            k = _apply_neox_rope(k, cos, sin)
            self.ctx_k[idx, :, :, first_slot:first_slot + first_chunk, :].copy_(k[:, :, :first_chunk, :])
            self.ctx_v[idx, :, :, first_slot:first_slot + first_chunk, :].copy_(v[:, :, :first_chunk, :])
            if rem > 0:
                self.ctx_k[idx, :, :, :rem, :].copy_(k[:, :, first_chunk:, :])
                self.ctx_v[idx, :, :, :rem, :].copy_(v[:, :, first_chunk:, :])

        if self.ctx_hi == 0 or start_pos != self.ctx_hi:
            self.ctx_lo = start_pos
        self.ctx_hi = start_pos + n
        self.ctx_lo = max(self.ctx_lo, self.ctx_hi - win)

    def _gather_context_kv(self, layer_idx: int, c_lo: int, c_hi: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        length = c_hi - c_lo
        if length <= 0:
            return None
        first_slot = c_lo % self.ring_cap
        first_chunk = min(length, self.ring_cap - first_slot)
        if first_chunk == length:
            return (
                self.ctx_k[layer_idx, :, :, first_slot:first_slot + length, :],
                self.ctx_v[layer_idx, :, :, first_slot:first_slot + length, :],
            )
        rem = length - first_chunk
        k = torch.cat(
            (self.ctx_k[layer_idx, :, :, first_slot:, :], self.ctx_k[layer_idx, :, :, :rem, :]),
            dim=2,
        )
        v = torch.cat(
            (self.ctx_v[layer_idx, :, :, first_slot:, :], self.ctx_v[layer_idx, :, :, :rem, :]),
            dim=2,
        )
        return k, v

    def _get_mask_embed(self, target_embed_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        fn_id = id(target_embed_fn)
        if self._mask_embed_cache is not None and self._mask_embed_cache[0] == fn_id:
            return self._mask_embed_cache[1]
        mask_id_t = torch.tensor([[self.cfg.mask_token_id]], device=self.device, dtype=torch.long)
        emb = target_embed_fn(mask_id_t).to(device=self.device, dtype=self.dtype) * self.cfg.input_embedding_scale
        self._mask_embed_cache = (fn_id, emb)
        return emb

    def _run_draft_graph_body(
        self,
        target_embed_fn: Callable[[torch.Tensor], torch.Tensor],
        target_lm_head_weight: torch.Tensor,
        valid_vocab_size: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full 5-layer bidirectional draft + FP8 screening lm_head + fused greedy selector (100% CUDA-Graphable)."""
        cfg = self.cfg
        b_size = cfg.block_size
        anchor_ptr = self._draft_meta_gpu[0:1]
        pos0_ptr = self._draft_meta_gpu[1:2]
        anchor_emb = target_embed_fn(anchor_ptr.view(1, 1)).to(device=self.device, dtype=self.dtype) * cfg.input_embedding_scale
        mask_emb = self._get_mask_embed(target_embed_fn)
        x = torch.cat((anchor_emb, mask_emb.expand(1, b_size - 1, cfg.hidden_size)), dim=1)

        n_heads = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        gqa = n_heads // n_kv
        head_dim = cfg.head_dim
        kv_dim = n_kv * head_dim
        ff = cfg.intermediate_size
        groups = cfg.hidden_size // cfg.conv_group_size
        use_fp8 = self._fp8_ready
        num_splits = 4
        scaling_log2 = (head_dim ** -0.5) * 1.4426950408889634
        part_out, part_m, part_l = self._draft_attn_scratch

        q_roped = torch.empty((n_heads, b_size, head_dim), device=self.device, dtype=self.dtype)
        k_roped = torch.empty((n_kv, b_size, head_dim), device=self.device, dtype=self.dtype)
        attn_out = torch.empty((1, b_size, n_heads * head_dim), device=self.device, dtype=self.dtype)

        for idx, layer in enumerate(self.layers):
            residual = x
            h = _rms_norm(x, layer.input_layernorm, cfg.rms_norm_eps)
            dyn_a = F.linear(h, layer.attn_conv_proj).view(1, b_size, 2, cfg.conv_kernel_size, groups)
            h = grouped_dynamic_causal_conv(h, dyn_a[:, :, 0], layer.attn_conv_base[0], cfg.conv_group_size)

            if use_fp8 and layer.q_fp8 is not None:
                q_lin = self._fp8_linear(h, layer.q_fp8[0], layer.q_fp8[1])
                kv = self._fp8_linear(h, layer.kv_fp8[0], layer.kv_fp8[1])
            else:
                q_lin = F.linear(h, layer.q_proj)
                kv = F.linear(h, layer.kv_proj)

            q_raw = q_lin[0].view(b_size, n_heads, head_dim)
            k_raw = kv[0, :, :kv_dim].view(b_size, n_kv, head_dim)
            v_raw = kv[0, :, kv_dim:].view(b_size, n_kv, head_dim)

            _dflash2_rmsnorm_rope_gpu_kernel[(n_heads, b_size)](
                q_raw, layer.q_norm, self.inv_freq, pos0_ptr, q_roped,
                q_raw.stride(0), q_raw.stride(1), q_roped.stride(0), q_roped.stride(1),
                EPS=cfg.rms_norm_eps, HEAD_DIM=head_dim, HALF_DIM=head_dim // 2, num_warps=4,
            )
            _dflash2_rmsnorm_rope_gpu_kernel[(n_kv, b_size)](
                k_raw, layer.k_norm, self.inv_freq, pos0_ptr, k_roped,
                k_raw.stride(0), k_raw.stride(1), k_roped.stride(0), k_roped.stride(1),
                EPS=cfg.rms_norm_eps, HEAD_DIM=head_dim, HALF_DIM=head_dim // 2, num_warps=4,
            )

            rk = self.ctx_k[idx, 0]
            rv = self.ctx_v[idx, 0]
            _dflash2_ring_write_gpu_kernel[(n_kv, b_size)](
                k_roped, v_raw, rk, rv, pos0_ptr, self._draft_bsize_gpu,
                k_roped.stride(0), k_roped.stride(1), v_raw.stride(0), v_raw.stride(1),
                rk.stride(0), rk.stride(1), rv.stride(0), rv.stride(1),
                RING_CAP=self.ring_cap, HEAD_DIM=head_dim, num_warps=4,
            )

            _dflash2_ring_attn_p1[(n_kv, num_splits)](
                q_roped, rk, rv, self._draft_meta_gpu,
                part_out, part_m, part_l,
                scaling_log2,
                q_roped.stride(0), q_roped.stride(1),
                rk.stride(0), rk.stride(1),
                rv.stride(0), rv.stride(1),
                NUM_HEADS=n_heads, GQA=gqa, B_SIZE=b_size, Q_ROWS=gqa * b_size,
                HEAD_DIM=head_dim, SLIDING_WINDOW=cfg.sliding_window, RING_CAP=self.ring_cap,
                NUM_SPLITS=num_splits, BLOCK_KV=32, num_warps=4,
            )
            _dflash2_ring_attn_p2[(b_size * n_heads,)](
                part_out, part_m, part_l, attn_out,
                HEAD_DIM=head_dim, NUM_SPLITS=num_splits, num_warps=4,
            )

            z = self._fp8_linear(attn_out, layer.o_fp8[0], layer.o_fp8[1]) if (use_fp8 and layer.o_fp8 is not None) else F.linear(attn_out, layer.o_proj)
            x = grouped_dynamic_causal_conv(z, dyn_a[:, :, 1], layer.attn_conv_base[1], cfg.conv_group_size, residual=residual)

            residual = x
            h = _rms_norm(x, layer.post_attention_layernorm, cfg.rms_norm_eps)
            dyn_m = F.linear(h, layer.mlp_conv_proj).view(1, b_size, 2, cfg.conv_kernel_size, groups)
            h = grouped_dynamic_causal_conv(h, dyn_m[:, :, 0], layer.mlp_conv_base[0], cfg.conv_group_size)
            gu = self._fp8_linear(h, layer.gu_fp8[0], layer.gu_fp8[1]) if (use_fp8 and layer.gu_fp8 is not None) else F.linear(h, layer.gate_up_proj)
            act = F.silu(gu[..., :ff]) * gu[..., ff:]
            z = self._fp8_linear(act, layer.dn_fp8[0], layer.dn_fp8[1]) if (use_fp8 and layer.dn_fp8 is not None) else F.linear(act, layer.down_proj)
            x = grouped_dynamic_causal_conv(z, dyn_m[:, :, 1], layer.mlp_conv_base[1], cfg.conv_group_size, residual=residual)

        draft_hidden = _rms_norm(x[:, 1:, :], self.norm, cfg.rms_norm_eps).squeeze(0)
        lm_fp8 = self._get_lm_head_fp8(target_lm_head_weight, valid_vocab_size)
        if lm_fp8 is not None:
            raw_logits = self._fp8_linear(draft_hidden, lm_fp8[0], lm_fp8[1])[:, :lm_fp8[2]]
        else:
            lm_w = target_lm_head_weight if valid_vocab_size is None else target_lm_head_weight[: int(valid_vocab_size)]
            raw_logits = F.linear(draft_hidden.to(lm_w.dtype), lm_w)

        gamma = b_size - 1
        top_k = min(cfg.selector_top_k, int(raw_logits.shape[-1]))
        unary_logits = raw_logits.float() * cfg.output_multiplier
        if cfg.selector_softcap_mode == "before_correction" and cfg.final_logit_softcapping > 0:
            unary_logits = apply_logit_softcap(unary_logits, cfg.final_logit_softcapping)
        unary, candidates = torch.topk(unary_logits, top_k, dim=-1, sorted=False)
        g_proj = F.linear(draft_hidden.to(self.dtype), self.sel_hidden_proj).float()
        return unary.contiguous(), candidates.contiguous(), g_proj.contiguous()

    def _ensure_draft_graph(
        self,
        target_embed_fn: Callable[[torch.Tensor], torch.Tensor],
        target_lm_head_weight: torch.Tensor,
        valid_vocab_size: int | None,
    ) -> bool:
        cfg = self.cfg
        gqa = cfg.num_attention_heads // cfg.num_key_value_heads
        q_rows = gqa * cfg.block_size
        if not (
            _HAS_TRITON
            and self.device.type == "cuda"
            and (q_rows & (q_rows - 1)) == 0
            and q_rows >= 16
            and (cfg.selector_top_k & (cfg.selector_top_k - 1)) == 0
            and (cfg.selector_rank & (cfg.selector_rank - 1)) == 0
            and cfg.conv_kernel_size == 2
        ):
            return False
        key = (id(target_embed_fn), target_lm_head_weight.data_ptr(), int(valid_vocab_size or 0))
        if self._draft_graph is not None and self._draft_graph_key == key:
            return True

        self._draft_graph = None
        self._draft_meta_gpu = torch.zeros((4,), device=self.device, dtype=torch.long)
        self._draft_meta_cpu = torch.zeros((4,), dtype=torch.long, pin_memory=True)
        self._draft_bsize_gpu = torch.tensor([cfg.block_size], device=self.device, dtype=torch.long)
        self._draft_out_tokens = torch.empty((cfg.block_size - 1,), device=self.device, dtype=torch.long)
        num_splits = 4
        rows = cfg.block_size * cfg.num_attention_heads
        self._draft_attn_scratch = (
            torch.empty((rows, num_splits, cfg.head_dim), device=self.device, dtype=torch.float32),
            torch.empty((rows, num_splits), device=self.device, dtype=torch.float32),
            torch.empty((rows, num_splits), device=self.device, dtype=torch.float32),
        )
        self._get_mask_embed(target_embed_fn)
        self._get_lm_head_fp8(target_lm_head_weight, valid_vocab_size)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._draft_meta_gpu[0] = 0
            self._draft_meta_gpu[1] = 8
            self._draft_meta_gpu[2] = 0
            self._draft_meta_gpu[3] = 8
            for _ in range(2):
                _ = self._run_draft_graph_body(target_embed_fn, target_lm_head_weight, valid_vocab_size)
        torch.cuda.current_stream().wait_stream(side)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._draft_out_unary, self._draft_out_cands, self._draft_out_gproj = self._run_draft_graph_body(
                target_embed_fn, target_lm_head_weight, valid_vocab_size
            )
        self._draft_graph = g
        self._draft_graph_key = key
        return True

    def _select_from_topk(
        self,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        g_proj: torch.Tensor,
        anchor_token_id: int,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
        anchor_ptr_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cfg = self.cfg
        gamma = int(unary.shape[0])
        top_k = int(unary.shape[1])

        if (
            temperature <= 0.0
            and _HAS_TRITON
            and unary.is_cuda
            and (top_k & (top_k - 1)) == 0
            and (cfg.selector_rank & (cfg.selector_rank - 1)) == 0
        ):
            if anchor_ptr_gpu is None:
                self._anchor_t_gpu.fill_(int(anchor_token_id))
                anchor_ptr_gpu = self._anchor_t_gpu.view(-1)
            out_tokens = self._draft_out_tokens if (self._draft_out_tokens is not None and self._draft_out_tokens.shape[0] == gamma) else torch.empty((gamma,), device=unary.device, dtype=torch.long)
            _dflash2_select_greedy_kernel[(1,)](
                unary.contiguous(), candidates.contiguous(), g_proj.contiguous(),
                self.sel_pred_codebook, self.sel_succ_codebook, out_tokens,
                anchor_ptr_gpu,
                GAMMA=gamma, TOP_K=top_k, RANK=cfg.selector_rank,
                SOFTCAP=float(cfg.final_logit_softcapping),
                AFTER_CORRECTION=(cfg.selector_softcap_mode == "after_correction"),
                num_warps=4,
            )
            return out_tokens, candidates, None

        prev_t = anchor_ptr_gpu[0] if anchor_ptr_gpu is not None else torch.tensor(int(anchor_token_id), device=unary.device, dtype=torch.long)
        chosen: list[torch.Tensor] = []
        q_rows: list[torch.Tensor] = []

        for d in range(gamma):
            pg = self.sel_pred_codebook[prev_t].float() * g_proj[d]
            succ = self.sel_succ_codebook[candidates[d]].float()
            scores = unary[d] + torch.mv(succ, pg)
            if cfg.selector_softcap_mode == "after_correction" and cfg.final_logit_softcapping > 0:
                scores = apply_logit_softcap(scores, cfg.final_logit_softcapping)

            if temperature > 0.0:
                q = torch.softmax(scores / float(temperature), dim=-1)
                idx = torch.multinomial(q, 1, generator=generator).squeeze(0)
                q_rows.append(q)
            else:
                idx = torch.argmax(scores, dim=-1)
            prev_t = candidates[d, idx]
            chosen.append(prev_t)

        draft_tokens = torch.stack(chosen, dim=0)
        draft_probs = torch.stack(q_rows, dim=0) if q_rows else None
        return draft_tokens, candidates, draft_probs

    def select_candidates(
        self,
        draft_hidden: torch.Tensor,
        raw_logits: torch.Tensor,
        anchor_token_id: int,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run the rank-256 bilinear candidate path selector over top-K logits for the gamma draft positions."""
        cfg = self.cfg
        top_k = min(cfg.selector_top_k, int(raw_logits.shape[-1]))
        unary_logits = raw_logits.float() * cfg.output_multiplier
        if cfg.selector_softcap_mode == "before_correction" and cfg.final_logit_softcapping > 0:
            unary_logits = apply_logit_softcap(unary_logits, cfg.final_logit_softcapping)
        unary, candidates = torch.topk(unary_logits, top_k, dim=-1, sorted=False)
        g = F.linear(draft_hidden.to(self.dtype), self.sel_hidden_proj).float()
        return self._select_from_topk(unary, candidates, g, anchor_token_id=anchor_token_id, temperature=temperature, generator=generator)

    @_inference_mode
    def draft_block(
        self,
        anchor_token_id: int,
        start_pos: int,
        target_embed_fn: Callable[[torch.Tensor], torch.Tensor],
        target_lm_head_weight: torch.Tensor,
        temperature: float = 0.0,
        valid_vocab_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run the 5-layer bidirectional DFlash 2 drafter + candidate selector for one block of size B=8."""
        cfg = self.cfg
        b_size = cfg.block_size
        c_lo = max(self.ctx_lo, start_pos - (cfg.sliding_window - 1))
        c_hi = min(self.ctx_hi, start_pos)
        if c_lo > start_pos:
            c_lo = start_pos

        # Fast path: single CUDA Graph replay for BOTH greedy (temp=0) and stochastic (temp>0) drafting!
        if self._ensure_draft_graph(target_embed_fn, target_lm_head_weight, valid_vocab_size):
            self._draft_meta_cpu[0] = int(anchor_token_id)
            self._draft_meta_cpu[1] = int(start_pos)
            self._draft_meta_cpu[2] = int(c_lo)
            self._draft_meta_cpu[3] = int(c_hi)
            self._draft_meta_gpu.copy_(self._draft_meta_cpu, non_blocking=True)
            self._draft_graph.replay()
            return self._select_from_topk(
                self._draft_out_unary, self._draft_out_cands, self._draft_out_gproj,
                anchor_token_id=anchor_token_id, temperature=temperature, generator=generator,
                anchor_ptr_gpu=self._draft_meta_gpu[0:1],
            )

        self._anchor_t_gpu.fill_(int(anchor_token_id))
        anchor_emb = target_embed_fn(self._anchor_t_gpu).to(device=self.device, dtype=self.dtype) * cfg.input_embedding_scale
        mask_emb = self._get_mask_embed(target_embed_fn)
        x = torch.cat((anchor_emb, mask_emb.expand(1, b_size - 1, cfg.hidden_size)), dim=1)

        block_pos = torch.arange(start_pos, start_pos + b_size, device=self.device, dtype=torch.long)
        cos, sin = self._rope_cos_sin(block_pos)
        ctx_len = max(0, c_hi - c_lo)

        attn_mask = None
        if ctx_len > cfg.sliding_window - b_size:
            k_pos = torch.cat((
                torch.arange(c_lo, c_hi, device=self.device, dtype=torch.long),
                block_pos,
            ))
            q_pos = block_pos[:, None]
            visible = (q_pos - k_pos[None, :] < cfg.sliding_window) & (k_pos[None, :] - q_pos < cfg.sliding_window)
            attn_mask = visible.view(1, 1, b_size, ctx_len + b_size)

        n_heads = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        head_dim = cfg.head_dim
        kv_dim = n_kv * head_dim
        ff = cfg.intermediate_size
        groups = cfg.hidden_size // cfg.conv_group_size
        use_fp8 = self._fp8_ready

        for idx, layer in enumerate(self.layers):
            residual = x
            h = _rms_norm(x, layer.input_layernorm, cfg.rms_norm_eps)
            dyn_a = F.linear(h, layer.attn_conv_proj).view(1, b_size, 2, cfg.conv_kernel_size, groups)
            h = grouped_dynamic_causal_conv(h, dyn_a[:, :, 0], layer.attn_conv_base[0], cfg.conv_group_size)

            if use_fp8 and layer.q_fp8 is not None:
                q_lin = self._fp8_linear(h, layer.q_fp8[0], layer.q_fp8[1])
                kv = self._fp8_linear(h, layer.kv_fp8[0], layer.kv_fp8[1])
            else:
                q_lin = F.linear(h, layer.q_proj)
                kv = F.linear(h, layer.kv_proj)

            q = _rms_norm(q_lin.view(1, b_size, n_heads, head_dim), layer.q_norm, cfg.rms_norm_eps).transpose(1, 2)
            k_blk = _rms_norm(kv[..., :kv_dim].view(1, b_size, n_kv, head_dim), layer.k_norm, cfg.rms_norm_eps).transpose(1, 2)
            v_blk = kv[..., kv_dim:].view(1, b_size, n_kv, head_dim).transpose(1, 2)

            q = _apply_neox_rope(q, cos, sin)
            k_blk = _apply_neox_rope(k_blk, cos, sin)

            ctx_kv = self._gather_context_kv(idx, c_lo, c_hi)
            if ctx_kv is not None:
                k = torch.cat((ctx_kv[0], k_blk), dim=2)
                v = torch.cat((ctx_kv[1], v_blk), dim=2)
            else:
                k, v = k_blk, v_blk

            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, enable_gqa=(n_heads != n_kv),
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, b_size, n_heads * head_dim)
            z = self._fp8_linear(attn_out, layer.o_fp8[0], layer.o_fp8[1]) if (use_fp8 and layer.o_fp8 is not None) else F.linear(attn_out, layer.o_proj)
            x = grouped_dynamic_causal_conv(z, dyn_a[:, :, 1], layer.attn_conv_base[1], cfg.conv_group_size, residual=residual)

            residual = x
            h = _rms_norm(x, layer.post_attention_layernorm, cfg.rms_norm_eps)
            dyn_m = F.linear(h, layer.mlp_conv_proj).view(1, b_size, 2, cfg.conv_kernel_size, groups)
            h = grouped_dynamic_causal_conv(h, dyn_m[:, :, 0], layer.mlp_conv_base[0], cfg.conv_group_size)
            gu = self._fp8_linear(h, layer.gu_fp8[0], layer.gu_fp8[1]) if (use_fp8 and layer.gu_fp8 is not None) else F.linear(h, layer.gate_up_proj)
            act = F.silu(gu[..., :ff]) * gu[..., ff:]
            z = self._fp8_linear(act, layer.dn_fp8[0], layer.dn_fp8[1]) if (use_fp8 and layer.dn_fp8 is not None) else F.linear(act, layer.down_proj)
            x = grouped_dynamic_causal_conv(z, dyn_m[:, :, 1], layer.mlp_conv_base[1], cfg.conv_group_size, residual=residual)

        draft_hidden = _rms_norm(x[:, 1:, :], self.norm, cfg.rms_norm_eps).squeeze(0)
        lm_fp8 = self._get_lm_head_fp8(target_lm_head_weight, valid_vocab_size)
        if lm_fp8 is not None:
            raw_logits = self._fp8_linear(draft_hidden, lm_fp8[0], lm_fp8[1])[:, :lm_fp8[2]]
        else:
            lm_w = target_lm_head_weight if valid_vocab_size is None else target_lm_head_weight[: int(valid_vocab_size)]
            raw_logits = F.linear(draft_hidden.to(lm_w.dtype), lm_w)
        return self.select_candidates(
            draft_hidden, raw_logits, anchor_token_id=anchor_token_id, temperature=temperature, generator=generator,
        )
