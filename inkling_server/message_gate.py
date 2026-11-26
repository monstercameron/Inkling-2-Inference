"""Fused cross-pass message gates used by the looped decoder."""

import types

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate


@triton.jit
def _gate_down(x, message, weights, output, H: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, COLS)
    a = tl.load(x + col, col < H, 0).to(tl.float32)
    b = tl.load(message + col, col < H, 0).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, axis=0) / H + 1e-6)
    b = b * tl.rsqrt(tl.sum(b * b, axis=0) / H + 1e-6)
    # Match the reference's cast before the down projection and its output
    # rounding before the FP32 forget and gain projections.
    a = a.to(weights.dtype.element_ty).to(tl.float32)
    b = b.to(weights.dtype.element_ty).to(tl.float32)
    wa = tl.load(weights + row * 2 * H + col, col < H, 0).to(tl.float32)
    wb = tl.load(weights + row * 2 * H + H + col, col < H, 0).to(tl.float32)
    reduced = tl.sum(a * wa + b * wb, axis=0)
    tl.store(output + row, reduced.to(weights.dtype.element_ty).to(tl.float32))


@triton.jit
def _gate_mix(x, message, hidden, forget_w, gain_w, output,
              H: tl.constexpr, R: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, COLS)
    hidden_values = tl.load(hidden + col, col < R, 0).to(tl.float32)
    forget = tl.sum(hidden_values * tl.load(forget_w + row * R + col, col < R, 0).to(tl.float32), axis=0)
    gain = tl.sum(hidden_values * tl.load(gain_w + row * R + col, col < R, 0).to(tl.float32), axis=0)
    forget = 2.0 * tl.sigmoid(2.0 * forget) - 1.0
    gain = 2.0 * tl.sigmoid(2.0 * gain) - 1.0
    a = tl.load(x + row).to(tl.float32)
    b = tl.load(message + row).to(tl.float32)
    tl.store(output + row, (1.0 - forget) * a + gain * b)


def message_gate(x, message, down, forget, gain):
    x = x.contiguous()
    message = message.contiguous()
    h = x.shape[-1]
    rank = down.shape[0]
    reduced = torch.empty((rank,), device=x.device, dtype=torch.float32)
    output = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _gate_down[(rank,)](x, message, down, reduced, h, triton.next_power_of_2(h))
    _gate_mix[(h,)](x, message, reduced, forget, gain, output, h, rank, triton.next_power_of_2(rank))
    return output


def install_message_gates(model):
    for module in model.modules():
        if not isinstance(module, Inkling2LoopMessageGate):
            continue
        original_forward = module.forward

        def forward(self, hidden_states, message, original=original_forward):
            if hidden_states.numel() == hidden_states.shape[-1]:
                return message_gate(hidden_states, message, self.down_proj.weight,
                                    self.forget_gate_proj.weight, self.message_gate_proj.weight)
            return original(hidden_states, message)

        module.forward = types.MethodType(forward, module)
