"""Triton kernels for single-token mixture-of-experts inference."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _expert_gate_up(x, weights, indices, activation, H: tl.constexpr, I: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(indices + slot).to(tl.int64)
    cols = tl.arange(0, K)
    x_values = tl.load(x + cols, cols < H, 0).to(tl.float32)
    base = expert * (2 * I * H) + row * H + cols
    gate = tl.sum(tl.load(weights + base, cols < H, 0).to(tl.float32) * x_values, axis=0)
    up = tl.sum(tl.load(weights + base + I * H, cols < H, 0).to(tl.float32) * x_values, axis=0)
    # Linear projections round to the activation dtype before the nonlinearities.
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    gate_cap = 4.0 * libdevice.tanh(gate / 4.0)
    up_cap = 25.0 * libdevice.tanh(up / 25.0)
    tl.store(activation + slot * I + row, gate_cap * tl.sigmoid(gate) * up_cap)


@triton.jit
def _expert_down(activation, weights, indices, output, H: tl.constexpr, I: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(indices + slot).to(tl.int64)
    cols = tl.arange(0, K)
    values = tl.load(activation + slot * I + cols, cols < I, 0).to(tl.float32)
    w = tl.load(weights + expert * H * I + row * I + cols, cols < I, 0).to(tl.float32)
    tl.store(output + slot * H + row, tl.sum(values * w, axis=0))


def decode_experts(hidden_states, indices, routing_weights, gate_up, down):
    count = indices.numel()
    hidden = hidden_states.shape[-1]
    intermediate = down.shape[-1]
    activation = torch.empty((count, intermediate), device=hidden_states.device, dtype=hidden_states.dtype)
    output = torch.empty((count, hidden), device=hidden_states.device, dtype=hidden_states.dtype)
    _expert_gate_up[(intermediate, count)](hidden_states, gate_up, indices, activation,
                                           hidden, intermediate, triton.next_power_of_2(hidden))
    _expert_down[(hidden, count)](activation, down, indices, output,
                                  hidden, intermediate, triton.next_power_of_2(intermediate))
    return (output.float() * routing_weights.float().reshape(-1, 1)).sum(dim=0, keepdim=True).to(hidden_states.dtype)
