"""Triton decode kernels for GPU-resident GGUF expert weights."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _fp16(lo, hi):
    return (lo.to(tl.uint16) | (hi.to(tl.uint16) << 8)).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _q4_k(weights, row_base, col, mask):
    base = row_base + (col // 256) * 144
    pos = col % 256
    d = _fp16(tl.load(weights + base, mask, 0), tl.load(weights + base + 1, mask, 0))
    dmin = _fp16(tl.load(weights + base + 2, mask, 0), tl.load(weights + base + 3, mask, 0))
    part = pos // 32
    slot = part % 4
    a = tl.load(weights + base + 4 + slot, mask, 0).to(tl.int32)
    b = tl.load(weights + base + 8 + slot, mask, 0).to(tl.int32)
    c = tl.load(weights + base + 12 + slot, mask, 0).to(tl.int32)
    scale = tl.where(part < 4, a & 63, (c & 15) | ((a >> 2) & 48))
    minimum = tl.where(part < 4, b & 63, (c >> 4) | ((b >> 2) & 48))
    packed = tl.load(weights + base + 16 + (part // 2) * 32 + pos % 32, mask, 0).to(tl.int32)
    q = (packed >> ((part % 2) * 4)) & 15
    return (d * scale * q - dmin * minimum).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _q5_or_q8(weights, row_base, col, mask, KIND: tl.constexpr):
    if KIND == 8:
        base = row_base + (col // 32) * 34
    else:
        base = row_base + (col // 32) * 22
    pos = col % 32
    scale = _fp16(tl.load(weights + base, mask, 0), tl.load(weights + base + 1, mask, 0))
    if KIND == 8:
        q = tl.load(weights + base + 2 + pos, mask, 0).to(tl.int8).to(tl.float32)
    else:
        packed = tl.load(weights + base + 6 + pos % 16, mask, 0).to(tl.int32)
        high = tl.load(weights + base + 2 + pos // 8, mask, 0).to(tl.int32)
        q = (((packed >> ((pos // 16) * 4)) & 15) | (((high >> (pos % 8)) & 1) << 4)) - 16
    return (scale * q).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gate_up(x, weights, indices, activation, H: tl.constexpr, I: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(indices + slot).to(tl.int64)
    col = tl.arange(0, K)
    row_bytes = H // 256 * 144
    gate_base = (expert * (2 * I) + row) * row_bytes
    up_base = gate_base + I * row_bytes
    x_values = tl.load(x + col, col < H, 0).to(tl.float32)
    gate = tl.sum(_q4_k(weights, gate_base, col, col < H) * x_values, axis=0)
    up = tl.sum(_q4_k(weights, up_base, col, col < H) * x_values, axis=0)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    gate_cap = 4.0 * libdevice.tanh(gate / 4.0)
    up_cap = 25.0 * libdevice.tanh(up / 25.0)
    tl.store(activation + slot * I + row, gate_cap * tl.sigmoid(gate) * up_cap)


@triton.jit
def _down(activation, weights, indices, output, H: tl.constexpr, I: tl.constexpr,
          KIND: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(indices + slot).to(tl.int64)
    col = tl.arange(0, K)
    row_bytes = I // 32 * (34 if KIND == 8 else 22)
    row_base = (expert * H + row) * row_bytes
    values = tl.load(activation + slot * I + col, col < I, 0).to(tl.float32)
    weights_f32 = _q5_or_q8(weights, row_base, col, col < I, KIND)
    tl.store(output + slot * H + row, tl.sum(values * weights_f32, axis=0))


def decode_compact_experts(hidden_states, indices, routing_weights, gate_up, down, intermediate, down_kind):
    hidden = hidden_states.shape[-1]
    count = indices.numel()
    activation = torch.empty((count, intermediate), device=hidden_states.device, dtype=hidden_states.dtype)
    output = torch.empty((count, hidden), device=hidden_states.device, dtype=hidden_states.dtype)
    _gate_up[(intermediate, count)](hidden_states, gate_up, indices, activation,
                                    hidden, intermediate, triton.next_power_of_2(hidden))
    _down[(hidden, count)](activation, down, indices, output,
                           hidden, intermediate, down_kind, triton.next_power_of_2(intermediate))
    return (output.float() * routing_weights.float().reshape(-1, 1)).sum(dim=0, keepdim=True).to(hidden_states.dtype)
