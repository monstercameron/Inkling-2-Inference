"""Fused one-token depthwise convolution and cache update."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution


@triton.jit
def _short_conv(x, state, weight, output, H: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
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
def _short_conv_prefill(ctx, x, weight, output, T, L, ctx_stride_b, ctx_stride_c, ctx_stride_l,
                        C: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    """Causal depthwise conv over [cached state, chunk] plus scaled residual, for multi-token prefill."""
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok = t < T
    c_ok = c < C
    mask = t_ok[:, None] & c_ok[None, :]
    base = ctx + b * ctx_stride_b + c[None, :] * ctx_stride_c
    pos = L - T + t[:, None]
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for j in tl.static_range(4):
        p = pos - 3 + j
        v = tl.load(base + p * ctx_stride_l, mask & (p >= 0), 0).to(tl.float32)
        # Like the reference, the convolution input and output use the weight dtype.
        v = v.to(weight.dtype.element_ty).to(tl.float32)
        conv += v * tl.load(weight + c * 4 + j, c_ok, 0).to(tl.float32)[None, :]
    conv = conv.to(weight.dtype.element_ty).to(tl.float32)
    offs = (b * T + t[:, None]) * C + c[None, :]
    current = tl.load(x + offs, mask, 0).to(tl.float32)
    tl.store(output + offs, (conv + current) * 0.4472135954999579, mask)


def short_conv_prefill(x, context, weight):
    """x [B, T, C] chunk, context [B, C, L] = cached left context + chunk (as returned by the cache)."""
    x = x.contiguous()
    batch, tokens, channels = x.shape
    output = torch.empty_like(x)
    block_t, block_c = 32, 128
    _short_conv_prefill[(triton.cdiv(tokens, block_t), triton.cdiv(channels, block_c), batch)](
        context, x, weight, output, tokens, context.shape[-1],
        context.stride(0), context.stride(1), context.stride(2),
        channels, block_t, block_c, num_warps=4)
    return output


def install_short_convolutions(model):
    for module in model.modules():
        if not isinstance(module, Inkling2LoopShortConvolution):
            continue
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
            context = hidden_states.float().transpose(1, 2)
            if cache is not None:
                context = cache.update_conv_state(context, index, state_idx=self.conv_idx,
                                                  conv_kernel_size=self.conv_kernel_size)
            return short_conv_prefill(hidden_states, context, weight.contiguous())

        module.forward = types.MethodType(forward, module)
