"""Fused static and dynamic short causal convolutions for decode and zero-copy prefill."""

import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopShortConvolution,
)


@triton.jit
def _short_conv(x, state, weight, output, H: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    """Single-token static depthwise conv + in-place FP32 state shift + scaled residual."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    channel = index % H
    current = tl.load(x + index, valid, 0).to(tl.float32)
    a = tl.load(state + index * 4 + 1, valid, 0).to(tl.float32)
    b = tl.load(state + index * 4 + 2, valid, 0).to(tl.float32)
    c = tl.load(state + index * 4 + 3, valid, 0).to(tl.float32)
    w0 = tl.load(weight + channel * 4, valid, 0).to(tl.float32)
    w1 = tl.load(weight + channel * 4 + 1, valid, 0).to(tl.float32)
    w2 = tl.load(weight + channel * 4 + 2, valid, 0).to(tl.float32)
    w3 = tl.load(weight + channel * 4 + 3, valid, 0).to(tl.float32)
    tl.store(state + index * 4, a, valid)
    tl.store(state + index * 4 + 1, b, valid)
    tl.store(state + index * 4 + 2, c, valid)
    tl.store(state + index * 4 + 3, current, valid)
    # The reference convolution casts its inputs and output to the weight dtype,
    # while retaining the original FP32 values in the recurrent state.
    conv_a = a.to(weight.dtype.element_ty).to(tl.float32)
    conv_b = b.to(weight.dtype.element_ty).to(tl.float32)
    conv_c = c.to(weight.dtype.element_ty).to(tl.float32)
    conv_current = current.to(weight.dtype.element_ty).to(tl.float32)
    conv = (conv_a * w0 + conv_b * w1 + conv_c * w2 + conv_current * w3)
    conv = conv.to(weight.dtype.element_ty).to(tl.float32)
    result = (conv + current) * 0.4472135954999579
    tl.store(output + index, result, valid)


def short_conv(x, state, weight):
    source = x.contiguous()
    output = torch.empty_like(source)
    count = source.numel()
    _short_conv[(triton.cdiv(count, 256),)](source, state, weight, output, source.shape[-1], count, 256)
    return output


@triton.jit
def _short_conv_prefill_zerocopy(
    x_ptr, prev_ptr, weight_ptr, out_ptr, stage_ptr,
    T, x_stride_b, x_stride_t,
    HAS_PREV: tl.constexpr,
    WRITE_STAGE: tl.constexpr,
    STAGE_W: tl.constexpr,
    C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-copy causal depthwise 4-tap conv directly on strided [B, T, C] + optional [B, C, 4] prev state + optional verify stage."""
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok = t < T
    c_ok = c < C
    mask = t_ok[:, None] & c_ok[None, :]
    x_base = x_ptr + b * x_stride_b
    prev_base = prev_ptr + b * C * 4

    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for j in tl.static_range(4):
        p = t[:, None] - (3 - j)
        in_x = mask & (p >= 0)
        safe_p = tl.where(p >= 0, p, 0)
        v = tl.load(x_base + safe_p * x_stride_t + c[None, :], mask=in_x, other=0.0).to(tl.float32)
        if HAS_PREV:
            in_prev = mask & (p < 0)
            prev_slot = tl.where(p < 0, 4 + p, 0)
            vp = tl.load(prev_base + c[None, :] * 4 + prev_slot, mask=in_prev, other=0.0).to(tl.float32)
            v = tl.where(p < 0, vp, v)
        # Match reference: cast convolution inputs and output to weight dtype.
        v = v.to(weight_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(weight_ptr + c * 4 + j, mask=c_ok, other=0.0).to(tl.float32)
        conv += v * w[None, :]

    conv = conv.to(weight_ptr.dtype.element_ty).to(tl.float32)
    current = tl.load(x_base + t[:, None] * x_stride_t + c[None, :], mask=mask, other=0.0).to(tl.float32)
    if WRITE_STAGE:
        # Fuse verify staging into the same kernel pass (saves 192 extra launches per verify step!).
        if tl.program_id(0) == 0:
            for j in tl.static_range(4):
                ps = tl.load(prev_base + c * 4 + j, mask=c_ok, other=0.0).to(tl.float32)
                tl.store(stage_ptr + c * STAGE_W + j, ps, mask=c_ok)
        tl.store(stage_ptr + c[None, :] * STAGE_W + (4 + t[:, None]), current, mask=mask)
    out_offs = (b * T + t[:, None]) * C + c[None, :]
    tl.store(out_ptr + out_offs, (conv + current) * 0.4472135954999579, mask=mask)


@triton.jit
def _dyn_short_conv_decode_kernel(
    x_ptr, state_ptr, static_w_ptr, dyn_w_ptr, out_ptr,
    H_KV: tl.constexpr, HEAD_DIM: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr,
):
    """Single-token dynamic short conv + in-place FP32 state shift + scaled residual (1/3)."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < C
    head = idx // HEAD_DIM

    current = tl.load(x_ptr + idx, valid, 0.0).to(tl.float32)
    a = tl.load(state_ptr + idx * 4 + 1, valid, 0.0).to(tl.float32)  # lag 3
    b = tl.load(state_ptr + idx * 4 + 2, valid, 0.0).to(tl.float32)  # lag 2
    c = tl.load(state_ptr + idx * 4 + 3, valid, 0.0).to(tl.float32)  # lag 1
    tl.store(state_ptr + idx * 4, a, valid)
    tl.store(state_ptr + idx * 4 + 1, b, valid)
    tl.store(state_ptr + idx * 4 + 2, c, valid)
    tl.store(state_ptr + idx * 4 + 3, current, valid)

    # static_w is [4, C] with static_w[lag, c]; dyn_w is [H_KV, 4] with dyn_w[h, lag]
    w0 = tl.load(static_w_ptr + 0 * C + idx, valid, 0.0).to(tl.float32) + tl.load(dyn_w_ptr + head * 4 + 0, valid, 0.0).to(tl.float32)
    w1 = tl.load(static_w_ptr + 1 * C + idx, valid, 0.0).to(tl.float32) + tl.load(dyn_w_ptr + head * 4 + 1, valid, 0.0).to(tl.float32)
    w2 = tl.load(static_w_ptr + 2 * C + idx, valid, 0.0).to(tl.float32) + tl.load(dyn_w_ptr + head * 4 + 2, valid, 0.0).to(tl.float32)
    w3 = tl.load(static_w_ptr + 3 * C + idx, valid, 0.0).to(tl.float32) + tl.load(dyn_w_ptr + head * 4 + 3, valid, 0.0).to(tl.float32)

    conv = current * w0 + c * w1 + b * w2 + a * w3
    tl.store(out_ptr + idx, (conv + current) * (1.0 / 3.0), valid)


@triton.jit
def _dyn_short_conv_prefill_kernel(
    x_ptr, prev_ptr, static_w_ptr, dyn_w_ptr, out_ptr, stage_ptr,
    T,
    HAS_PREV: tl.constexpr,
    WRITE_STAGE: tl.constexpr,
    STAGE_W: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-copy multi-token dynamic 4-tap causal conv directly on [B, T, C] + [B, C, 4] prev state + optional verify stage."""
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok = t < T
    c_ok = c < C
    mask = t_ok[:, None] & c_ok[None, :]
    head = c // HEAD_DIM

    x_base = x_ptr + b * T * C
    prev_base = prev_ptr + b * C * 4
    dyn_base = dyn_w_ptr + b * T * (H_KV * 4)

    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(4):
        p = t[:, None] - lag
        in_x = mask & (p >= 0)
        safe_p = tl.where(p >= 0, p, 0)
        v = tl.load(x_base + safe_p * C + c[None, :], mask=in_x, other=0.0).to(tl.float32)
        if HAS_PREV:
            in_prev = mask & (p < 0)
            prev_slot = tl.where(p < 0, 4 + p, 0)
            vp = tl.load(prev_base + c[None, :] * 4 + prev_slot, mask=in_prev, other=0.0).to(tl.float32)
            v = tl.where(p < 0, vp, v)
        sw = tl.load(static_w_ptr + lag * C + c, mask=c_ok, other=0.0).to(tl.float32)
        dw = tl.load(dyn_base + t[:, None] * (H_KV * 4) + head[None, :] * 4 + lag, mask=mask, other=0.0).to(tl.float32)
        conv += v * (sw[None, :] + dw)

    offs = (b * T + t[:, None]) * C + c[None, :]
    current = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if WRITE_STAGE:
        if tl.program_id(0) == 0:
            for j in tl.static_range(4):
                ps = tl.load(prev_base + c * 4 + j, mask=c_ok, other=0.0).to(tl.float32)
                tl.store(stage_ptr + c * STAGE_W + j, ps, mask=c_ok)
        tl.store(stage_ptr + c[None, :] * STAGE_W + (4 + t[:, None]), current, mask=mask)
    tl.store(out_ptr + offs, (conv + current) * (1.0 / 3.0), mask=mask)


def _extract_prev_and_update_conv_cache(hidden_states: torch.Tensor, cache, layer_idx: int, state_idx: int, kernel_size: int):
    """Read existing [B, C, 4] state (if any) and update cache using ONLY the tail 4 tokens (zero full-seq copy)."""
    if cache is None:
        return None
    layer = cache.layers[layer_idx]
    has_prev = bool(layer.has_previous_state[state_idx])
    prev_state = layer.conv_states[state_idx].clone() if has_prev else None
    tail = hidden_states[:, -kernel_size:, :].float().transpose(1, 2).contiguous()
    # Passing only the last `min(T, 4)` tokens updates `layer.conv_states[state_idx]` identically to passing all T tokens!
    cache.update_conv_state(tail, layer_idx, state_idx=state_idx, conv_kernel_size=kernel_size)
    return prev_state


def short_conv_prefill(
    x: torch.Tensor,
    prev_state: torch.Tensor | None,
    weight: torch.Tensor,
    verify_stage: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy causal static short conv on strided [B, T, C] with optional prev_state [B, C, 4] and fused verify stage."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    batch, tokens, channels = x.shape
    output = torch.empty((batch, tokens, channels), device=x.device, dtype=x.dtype)
    has_prev = prev_state is not None
    prev = prev_state.contiguous() if has_prev else x
    write_stage = verify_stage is not None
    stage = verify_stage if write_stage else prev
    stage_w = int(verify_stage.shape[-1]) if write_stage else 4
    block_t = 16 if tokens <= 16 else 32
    block_c = 128
    _short_conv_prefill_zerocopy[(triton.cdiv(tokens, block_t), triton.cdiv(channels, block_c), batch)](
        x, prev, weight.contiguous(), output, stage, tokens, x.stride(0), x.stride(1),
        HAS_PREV=has_prev, WRITE_STAGE=write_stage, STAGE_W=stage_w,
        C=channels, BLOCK_T=block_t, BLOCK_C=block_c, num_warps=4,
    )
    return output


def dynamic_short_conv_decode(x: torch.Tensor, state: torch.Tensor, static_weight: torch.Tensor, dyn_weights: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Single-token fused dynamic short conv + in-place state update."""
    x = x.contiguous()
    output = torch.empty_like(x)
    c = x.shape[-1]
    head_dim = c // num_heads
    _dyn_short_conv_decode_kernel[(triton.cdiv(c, 256),)](
        x, state, static_weight.contiguous(), dyn_weights.contiguous(), output,
        H_KV=num_heads, HEAD_DIM=head_dim, C=c, BLOCK=256, num_warps=4,
    )
    return output


def dynamic_short_conv_prefill(
    x: torch.Tensor,
    prev_state: torch.Tensor | None,
    static_weight: torch.Tensor,
    dyn_weights: torch.Tensor,
    num_heads: int,
    verify_stage: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy multi-token fused dynamic short conv on x [B, T, C] with optional fused verify stage."""
    x = x.contiguous()
    batch, tokens, channels = x.shape
    head_dim = channels // num_heads
    output = torch.empty_like(x)
    has_prev = prev_state is not None
    prev = prev_state.contiguous() if has_prev else x
    write_stage = verify_stage is not None
    stage = verify_stage if write_stage else prev
    stage_w = int(verify_stage.shape[-1]) if write_stage else 4
    block_t = 16 if tokens <= 16 else 32
    block_c = 128
    _dyn_short_conv_prefill_kernel[(triton.cdiv(tokens, block_t), triton.cdiv(channels, block_c), batch)](
        x, prev, static_weight.contiguous(), dyn_weights.contiguous(), output, stage, tokens,
        HAS_PREV=has_prev, WRITE_STAGE=write_stage, STAGE_W=stage_w,
        H_KV=num_heads, HEAD_DIM=head_dim, C=channels,
        BLOCK_T=block_t, BLOCK_C=block_c, num_warps=4,
    )
    return output


def install_short_convolutions(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopShortConvolution):
            original_forward = module.forward

            def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0,
                        original=original_forward, **kwargs):
                if conv_mask is not None or self.conv_kernel_size != 4 or kwargs.get("seq_idx") is not None:
                    return original(hidden_states, dynamic_input=dynamic_input, cache=cache, conv_mask=conv_mask,
                                    cache_offset=cache_offset, **kwargs)
                index = self.layer_idx + cache_offset
                if cache is not None and cache.is_recording_past(index):
                    return original(hidden_states, dynamic_input=dynamic_input, cache=cache, conv_mask=conv_mask,
                                    cache_offset=cache_offset, **kwargs)
                weight = self.conv1d.weight.reshape(-1, 4)
                if hidden_states.shape[1] == 1 and cache is not None:
                    state = cache.get_conv_state(index, state_idx=self.conv_idx)
                    if state is not None and state.shape[-1] == 4 and state.is_contiguous():
                        return short_conv(hidden_states, state, self.conv1d.weight)
                if cache is not None and hasattr(cache, "get_verify_conv_stage"):
                    prev_state = cache.get_conv_state(index, state_idx=self.conv_idx)
                    stage = cache.get_verify_conv_stage(index, self.conv_idx, hidden_states.shape[1])
                    return short_conv_prefill(hidden_states, prev_state, weight, verify_stage=stage)
                prev_state = _extract_prev_and_update_conv_cache(
                    hidden_states, cache, index, self.conv_idx, self.conv_kernel_size
                )
                return short_conv_prefill(hidden_states, prev_state, weight)

            module.forward = types.MethodType(forward, module)

        elif isinstance(module, Inkling2LoopDynamicShortConvolution):
            original_dyn_forward = module.forward

            def dyn_forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0,
                            original=original_dyn_forward, **kwargs):
                if conv_mask is not None or self.conv_kernel_size != 4 or kwargs.get("seq_idx") is not None:
                    return original(hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask,
                                    cache_offset=cache_offset, **kwargs)
                index = self.layer_idx + cache_offset
                if cache is not None and cache.is_recording_past(index):
                    return original(hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask,
                                    cache_offset=cache_offset, **kwargs)
                dyn_weights = F.linear(dynamic_input, self.weight_proj.weight)
                if hidden_states.shape[1] == 1 and hidden_states.shape[0] == 1 and cache is not None:
                    state = cache.get_conv_state(index, state_idx=self.conv_idx)
                    if state is not None and state.shape[-1] == 4 and state.is_contiguous():
                        return dynamic_short_conv_decode(
                            hidden_states, state, self.static_weight, dyn_weights, self.num_heads
                        )
                if cache is not None and hasattr(cache, "get_verify_conv_stage"):
                    prev_state = cache.get_conv_state(index, state_idx=self.conv_idx)
                    stage = cache.get_verify_conv_stage(index, self.conv_idx, hidden_states.shape[1])
                    return dynamic_short_conv_prefill(
                        hidden_states, prev_state, self.static_weight, dyn_weights, self.num_heads, verify_stage=stage
                    )
                prev_state = _extract_prev_and_update_conv_cache(
                    hidden_states, cache, index, self.conv_idx, self.conv_kernel_size
                )
                return dynamic_short_conv_prefill(
                    hidden_states, prev_state, self.static_weight, dyn_weights, self.num_heads
                )

            module.forward = types.MethodType(dyn_forward, module)
