"""Fused cross-pass message gates used by the looped decoder."""

import types

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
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
    forget = libdevice.tanh(forget)
    gain = libdevice.tanh(gain)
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


@triton.jit
def _gate_norm_prefill(x, message, out, H: tl.constexpr, BLOCK: tl.constexpr):
    """Per token: [rms_norm(x), rms_norm(message)] rounded to the down-projection dtype."""
    t = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < H
    a = tl.load(x + t * H + col, mask, 0).to(tl.float32)
    b = tl.load(message + t * H + col, mask, 0).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, axis=0) / H + 1e-6)
    b = b * tl.rsqrt(tl.sum(b * b, axis=0) / H + 1e-6)
    tl.store(out + t * 2 * H + col, a, mask)
    tl.store(out + t * 2 * H + H + col, b, mask)


@triton.jit
def _gate_mix_prefill(x, message, reduced, forget_w, gain_w, output, T,
                      H: tl.constexpr, R: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr):
    """(1 - tanh(r @ Wf.T)) * x + tanh(r @ Wg.T) * message with FP32 (IEEE) projections."""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    r = tl.arange(0, R)
    t_ok = t < T
    h_ok = h < H
    red = tl.load(reduced + t[:, None] * R + r[None, :], t_ok[:, None], 0).to(tl.float32)
    wf = tl.load(forget_w + h[None, :] * R + r[:, None], h_ok[None, :], 0).to(tl.float32)
    wg = tl.load(gain_w + h[None, :] * R + r[:, None], h_ok[None, :], 0).to(tl.float32)
    forget = tl.dot(red, wf, input_precision="ieee")
    gain = tl.dot(red, wg, input_precision="ieee")
    forget = libdevice.tanh(forget)
    gain = libdevice.tanh(gain)
    mask = t_ok[:, None] & h_ok[None, :]
    offs = t[:, None].to(tl.int64) * H + h[None, :]
    a = tl.load(x + offs, mask, 0).to(tl.float32)
    b = tl.load(message + offs, mask, 0).to(tl.float32)
    tl.store(output + offs, (1.0 - forget) * a + gain * b, mask)


def message_gate_prefill(x, message, down, forget, gain):
    """Multi-token message gate; the down projection uses the same BF16 GEMM as the reference."""
    shape = x.shape
    h = shape[-1]
    x = x.reshape(-1, h).contiguous()
    message = message.reshape(-1, h).contiguous()
    tokens = x.shape[0]
    rank = down.shape[0]
    normed = torch.empty((tokens, 2 * h), device=x.device, dtype=down.dtype)
    _gate_norm_prefill[(tokens,)](x, message, normed, h, triton.next_power_of_2(h))
    reduced = torch.nn.functional.linear(normed, down)
    output = torch.empty((tokens, h), device=x.device, dtype=torch.float32)
    if rank < 16 or rank & (rank - 1):
        reduced = reduced.float()
        forget_gate = torch.tanh(reduced @ forget.float().T)
        gain_gate = torch.tanh(reduced @ gain.float().T)
        return ((1 - forget_gate) * x.float() + gain_gate * message.float()).reshape(shape)
    block_t, block_h = 32, 64
    _gate_mix_prefill[(triton.cdiv(tokens, block_t), triton.cdiv(h, block_h))](
        x, message, reduced, forget, gain, output, tokens, h, rank, block_t, block_h, num_warps=4)
    return output.reshape(shape)


def install_message_gates(model):
    for module in model.modules():
        if not isinstance(module, Inkling2LoopMessageGate):
            continue

        def forward(self, hidden_states, message):
            if hidden_states.numel() == hidden_states.shape[-1]:
                return message_gate(hidden_states, message, self.down_proj.weight,
                                    self.forget_gate_proj.weight, self.message_gate_proj.weight)
            return message_gate_prefill(hidden_states, message, self.down_proj.weight,
                                        self.forget_gate_proj.weight, self.message_gate_proj.weight)

        module.forward = types.MethodType(forward, module)
