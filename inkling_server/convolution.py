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


def install_short_convolutions(model):
    for module in model.modules():
        if not isinstance(module, Inkling2LoopShortConvolution):
            continue
        original_forward = module.forward

        def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0,
                    original=original_forward, **kwargs):
            if hidden_states.shape[1] == 1 and cache is not None and conv_mask is None and self.conv_kernel_size == 4:
                index = self.layer_idx + cache_offset
                state = cache.get_conv_state(index, state_idx=self.conv_idx)
                if state is not None and state.shape[-1] == 4 and not cache.is_recording_past(index) and state.is_contiguous():
                    return short_conv(hidden_states, state, self.conv1d.weight)
            return original(hidden_states, dynamic_input=dynamic_input, cache=cache, conv_mask=conv_mask,
                            cache_offset=cache_offset, **kwargs)

        module.forward = types.MethodType(forward, module)
