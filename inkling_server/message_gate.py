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
def _gate_mix_tiled(x, message, hidden, forget_w, gain_w, output,
                    H: tl.constexpr, R: tl.constexpr, COLS: tl.constexpr, BLOCK_H: tl.constexpr):
    """Tiled single-token gate mix: processes BLOCK_H output channels per CTA (72 CTAs vs 2304)."""
    rows = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    r_ok = rows < H
    col = tl.arange(0, COLS)
    c_ok = col < R
    hidden_values = tl.load(hidden + col, c_ok, 0.0).to(tl.float32)
    wf = tl.load(forget_w + rows[:, None] * R + col[None, :], r_ok[:, None] & c_ok[None, :], 0.0).to(tl.float32)
    wg = tl.load(gain_w + rows[:, None] * R + col[None, :], r_ok[:, None] & c_ok[None, :], 0.0).to(tl.float32)
    forget = libdevice.tanh(tl.sum(wf * hidden_values[None, :], axis=1))
    gain = libdevice.tanh(tl.sum(wg * hidden_values[None, :], axis=1))
    a = tl.load(x + rows, r_ok, 0.0).to(tl.float32)
    b = tl.load(message + rows, r_ok, 0.0).to(tl.float32)
    tl.store(output + rows, (1.0 - forget) * a + gain * b, r_ok)


def message_gate(x, message, down, forget, gain):
    x = x.contiguous()
    message = message.contiguous()
    h = x.shape[-1]
    rank = down.shape[0]
    reduced = torch.empty((rank,), device=x.device, dtype=torch.float32)
    output = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _gate_down[(rank,)](x, message, down, reduced, h, triton.next_power_of_2(h), num_warps=4)
    block_h = 32 if h >= 256 else 16
    _gate_mix_tiled[(triton.cdiv(h, block_h),)](
        x, message, reduced, forget, gain, output, h, rank, triton.next_power_of_2(rank), block_h, num_warps=4
    )
    return output


@triton.jit
def _inv_rms_pair_kernel(
    x_ptr, m_ptr, inv_x_ptr, inv_m_ptr,
    x_stride_t, m_stride_t,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    """Compute per-token 1/rms(x) and 1/rms(m) (writes only 2 floats/token instead of 2*H BF16 = 75 MB!)."""
    t = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < H
    a = tl.load(x_ptr + t * x_stride_t + col, mask, 0.0).to(tl.float32)
    b = tl.load(m_ptr + t * m_stride_t + col, mask, 0.0).to(tl.float32)
    tl.store(inv_x_ptr + t, tl.rsqrt(tl.sum(a * a, axis=0) / H + 1.0e-6))
    tl.store(inv_m_ptr + t, tl.rsqrt(tl.sum(b * b, axis=0) / H + 1.0e-6))


@triton.jit
def _gate_down_fused_prefill(
    x_ptr, m_ptr, inv_x_ptr, inv_m_ptr, down_w_ptr, red_ptr,
    T, x_stride_t, m_stride_t,
    H: tl.constexpr, R: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """Fused (rms_norm(x) @ W_x.T + rms_norm(m) @ W_m.T).to(down_dtype) with ZERO 2*H intermediate buffer!"""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_ok = t < T
    r = tl.arange(0, R)
    ix = tl.load(inv_x_ptr + t, t_ok, 0.0)
    im = tl.load(inv_m_ptr + t, t_ok, 0.0)
    acc = tl.zeros((BLOCK_T, R), dtype=tl.float32)
    w_dtype = down_w_ptr.dtype.element_ty

    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        h_ok = h < H
        mask = t_ok[:, None] & h_ok[None, :]
        a = (tl.load(x_ptr + t[:, None].to(tl.int64) * x_stride_t + h[None, :], mask, 0.0).to(tl.float32) * ix[:, None]).to(w_dtype)
        b = (tl.load(m_ptr + t[:, None].to(tl.int64) * m_stride_t + h[None, :], mask, 0.0).to(tl.float32) * im[:, None]).to(w_dtype)
        wa = tl.load(down_w_ptr + r[None, :] * (2 * H) + h[:, None], h_ok[:, None], 0.0)
        wb = tl.load(down_w_ptr + r[None, :] * (2 * H) + H + h[:, None], h_ok[:, None], 0.0)
        acc = tl.dot(a, wa, acc)
        acc = tl.dot(b, wb, acc)

    tl.store(red_ptr + t[:, None].to(tl.int64) * R + r[None, :], acc.to(w_dtype), mask=t_ok[:, None])


@triton.jit
def _gate_mix_prefill(x, message, reduced, forget_w, gain_w, output, T,
                      x_stride_t, m_stride_t,
                      H: tl.constexpr, R: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr):
    """(1 - tanh(r @ Wf.T)) * x + tanh(r @ Wg.T) * message using Tensor-Core TF32 dot."""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    r = tl.arange(0, R)
    t_ok = t < T
    h_ok = h < H
    red = tl.load(reduced + t[:, None] * R + r[None, :], t_ok[:, None], 0.0).to(tl.float32)
    wf = tl.load(forget_w + h[None, :] * R + r[:, None], h_ok[None, :], 0.0).to(tl.float32)
    wg = tl.load(gain_w + h[None, :] * R + r[:, None], h_ok[None, :], 0.0).to(tl.float32)
    forget = libdevice.tanh(tl.dot(red, wf, input_precision="tf32"))
    gain = libdevice.tanh(tl.dot(red, wg, input_precision="tf32"))
    mask = t_ok[:, None] & h_ok[None, :]
    t64 = t[:, None].to(tl.int64)
    a = tl.load(x + t64 * x_stride_t + h[None, :], mask, 0.0).to(tl.float32)
    b = tl.load(message + t64 * m_stride_t + h[None, :], mask, 0.0).to(tl.float32)
    tl.store(output + t64 * H + h[None, :], (1.0 - forget) * a + gain * b, mask)


def message_gate_prefill(x, message, down, forget, gain):
    """Multi-token message gate: zero [T, 2*H] intermediate buffer, supports strided messages from unbind."""
    shape = x.shape
    h = shape[-1]
    if x.ndim == 3 and x.shape[0] == 1 and x.stride(-1) == 1:
        x_2d = x[0]
    else:
        x_2d = x.reshape(-1, h).contiguous()
    if message.ndim == 3 and message.shape[0] == 1 and message.stride(-1) == 1:
        m_2d = message[0]
    else:
        m_2d = message.reshape(-1, h).contiguous()

    tokens = x_2d.shape[0]
    rank = down.shape[0]
    x_st, m_st = x_2d.stride(0), m_2d.stride(0)

    if rank < 16 or (rank & (rank - 1)):
        x_c = x_2d.contiguous().float()
        m_c = m_2d.contiguous().float()
        nx = x_c * torch.rsqrt(x_c.square().mean(-1, keepdim=True) + 1e-6)
        nm = m_c * torch.rsqrt(m_c.square().mean(-1, keepdim=True) + 1e-6)
        reduced = torch.nn.functional.linear(torch.cat([nx, nm], dim=-1).to(down.dtype), down).float()
        forget_gate = torch.tanh(reduced @ forget.float().T)
        gain_gate = torch.tanh(reduced @ gain.float().T)
        return ((1.0 - forget_gate) * x_c + gain_gate * m_c).reshape(shape)

    inv_x = torch.empty((tokens,), device=x.device, dtype=torch.float32)
    inv_m = torch.empty((tokens,), device=x.device, dtype=torch.float32)
    _inv_rms_pair_kernel[(tokens,)](x_2d, m_2d, inv_x, inv_m, x_st, m_st, h, triton.next_power_of_2(h), num_warps=4)

    reduced = torch.empty((tokens, rank), device=x.device, dtype=down.dtype)
    block_t_down = 64
    _gate_down_fused_prefill[(triton.cdiv(tokens, block_t_down),)](
        x_2d, m_2d, inv_x, inv_m, down, reduced,
        tokens, x_st, m_st, h, rank, block_t_down, 64, num_warps=4,
    )

    output = torch.empty((tokens, h), device=x.device, dtype=torch.float32)
    block_t, block_h = 64, 64
    _gate_mix_prefill[(triton.cdiv(tokens, block_t), triton.cdiv(h, block_h))](
        x_2d, m_2d, reduced, forget, gain, output, tokens, x_st, m_st, h, rank, block_t, block_h, num_warps=4,
    )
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
