"""Native Blackwell NVFP4 and MXFP8 quantized matmul and streamed file reading."""

import torch
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from .errors import ModelLoadCancelled


def read_file_gpu(file, offset: int, n_bytes: int, *, chunk_bytes=8 * 1024 * 1024,
                  cancel=None, progress=None) -> torch.Tensor:
    """Copy a raw tensor slice from a file to GPU memory using a bounded host buffer."""
    if n_bytes < 0 or chunk_bytes <= 0:
        raise ValueError("Tensor size and chunk size must be valid")
    if cancel is not None and cancel.is_set():
        raise ModelLoadCancelled("Model loading was cancelled.")
    output = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    if not n_bytes:
        return output
    buffer = bytearray(min(chunk_bytes, n_bytes))
    file.seek(offset)
    for first in range(0, n_bytes, len(buffer)):
        if cancel is not None and cancel.is_set():
            output = None
            raise ModelLoadCancelled("Model loading was cancelled.")
        chunk = memoryview(buffer)[:min(len(buffer), n_bytes - first)]
        read = 0
        while read < len(chunk):
            size = file.readinto(chunk[read:])
            if not size:
                raise EOFError("The checkpoint tensor ends before its declared size")
            read += size
        output[first:first + len(chunk)].copy_(torch.frombuffer(chunk, dtype=torch.uint8))
        if progress:
            progress(first + len(chunk))
    return output


def swizzle_block_scales_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    """Pack 2D (M, K_blocks) or 3D (E, M, K_blocks) block scales into cuBLASLt SWIZZLE_32_4_4 layout."""
    if scales.ndim == 2:
        rows, cols = scales.shape
        rm = (rows + 127) // 128 * 128
        cm = (cols + 3) // 4 * 4
        if rm == rows and cm == cols:
            padded = scales.contiguous()
        else:
            padded = torch.zeros((rm, cm), dtype=scales.dtype, device=scales.device)
            padded[:rows, :cols] = scales
        return padded.view(rm // 128, 4, 32, cm // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)
    if scales.ndim == 3:
        experts, rows, cols = scales.shape
        rm = (rows + 127) // 128 * 128
        cm = (cols + 3) // 4 * 4
        if rm == rows and cm == cols:
            padded = scales.contiguous()
        else:
            padded = torch.zeros((experts, rm, cm), dtype=scales.dtype, device=scales.device)
            padded[:, :rows, :cols] = scales
        return padded.view(experts, rm // 128, 4, 32, cm // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().view(experts, -1)
    raise ValueError(f"Expected 2D or 3D block scales, got shape {tuple(scales.shape)}")


@triton.jit
def _e2m1_quantize(u):
    """Round FP32 values to nearest-even FP4 E2M1 codes (0..15) and return (code_uint8, reconstructed_fp32)."""
    sign = tl.where(u < 0.0, 8, 0)
    a = tl.abs(u)
    code = tl.where(a <= 0.25, 0,
           tl.where(a < 0.75, 1,
           tl.where(a <= 1.25, 2,
           tl.where(a < 1.75, 3,
           tl.where(a <= 2.50, 4,
           tl.where(a < 3.50, 5,
           tl.where(a <= 5.00, 6, 7)))))))
    mag = tl.where(code == 0, 0.0,
          tl.where(code == 1, 0.5,
          tl.where(code == 2, 1.0,
          tl.where(code == 3, 1.5,
          tl.where(code == 4, 2.0,
          tl.where(code == 5, 3.0,
          tl.where(code == 6, 4.0, 6.0)))))))
    rec = tl.where(u < 0.0, -mag, mag)
    return (code | sign).to(tl.uint8), rec


@triton.jit
def _quantize_nvfp4_kernel(
    x_ptr,
    global_scale_ptr,
    out_q_ptr,
    out_s_ptr,
    K: tl.constexpr,
    C_TILES: tl.constexpr,
    PER_ROW_SWIZZLE: tl.constexpr,
    ROW_SWIZZLE_STRIDE: tl.constexpr,
):
    """One 16-element block per program: NVFP4 fouroversix_mae + fused SWIZZLE_32_4_4 scale store."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    pair = tl.arange(0, 8)

    global_scale = tl.load(global_scale_ptr + row).to(tl.float32)
    base = row * K + blk * 16
    ev = tl.load(x_ptr + base + pair * 2).to(tl.float32)
    od = tl.load(x_ptr + base + pair * 2 + 1).to(tl.float32)
    bmax = tl.maximum(tl.max(tl.abs(ev), axis=0), tl.max(tl.abs(od), axis=0))

    # Candidate 6: map block amax to FP4 max 6.0.
    s6_raw = tl.minimum(bmax / (6.0 * global_scale), 448.0)
    s6_f8 = s6_raw.to(tl.float8e4nv)
    s6_f32 = s6_f8.to(tl.float32)
    inv6 = tl.where(s6_f32 > 0.0, 1.0 / (s6_f32 * global_scale), 0.0)
    ev_c6, ev_r6 = _e2m1_quantize(ev * inv6)
    od_c6, od_r6 = _e2m1_quantize(od * inv6)
    step6 = s6_f32 * global_scale
    mae6 = tl.sum(tl.abs(ev - ev_r6 * step6) + tl.abs(od - od_r6 * step6), axis=0)

    # Candidate 4 (Four-Over-Six): map block amax to 4.0 when L1 MAE is lower.
    s4_raw = tl.minimum(bmax / (4.0 * global_scale), 448.0)
    s4_f8 = s4_raw.to(tl.float8e4nv)
    s4_f32 = s4_f8.to(tl.float32)
    inv4 = tl.where(s4_f32 > 0.0, 1.0 / (s4_f32 * global_scale), 0.0)
    ev_c4, ev_r4 = _e2m1_quantize(ev * inv4)
    od_c4, od_r4 = _e2m1_quantize(od * inv4)
    step4 = s4_f32 * global_scale
    mae4 = tl.sum(tl.abs(ev - ev_r4 * step4) + tl.abs(od - od_r4 * step4), axis=0)

    use4 = mae4 < mae6
    chosen_scale = tl.where(use4, s4_f8, s6_f8)
    ev_code = tl.where(use4, ev_c4, ev_c6)
    od_code = tl.where(use4, od_c4, od_c6)
    packed = ev_code | (od_code << 4)
    tl.store(out_q_ptr + row * (K // 2) + blk * 8 + pair, packed)

    if PER_ROW_SWIZZLE:
        swizzle_row_base = row * ROW_SWIZZLE_STRIDE
        r_tile = 0
        r_q = 0
        r_m = 0
    else:
        swizzle_row_base = 0
        r_tile = row // 128
        r_in = row % 128
        r_q = r_in // 32
        r_m = r_in % 32
    c_tile = blk // 4
    c_m = blk % 4
    swizzle_idx = swizzle_row_base + ((((r_tile * C_TILES + c_tile) * 32 + r_m) * 4 + r_q) * 4 + c_m)
    tl.store(out_s_ptr + swizzle_idx, chosen_scale)


@triton.jit
def _quantize_mxfp8_kernel(
    x_ptr,
    out_q_ptr,
    out_s_ptr,
    K: tl.constexpr,
    C_TILES: tl.constexpr,
    PER_ROW_SWIZZLE: tl.constexpr,
    ROW_SWIZZLE_STRIDE: tl.constexpr,
):
    """One 32-element block per program: MXFP8 (E4M3 + UE8M0) + fused SWIZZLE_32_4_4 scale store."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = tl.arange(0, 32)
    base = row * K + blk * 32
    vals = tl.load(x_ptr + base + offs).to(tl.float32)
    bmax = tl.max(tl.abs(vals), axis=0)
    safe_ratio = tl.maximum(bmax / 448.0, 1.0e-38)
    exp_f = tl.ceil(tl.log2(safe_ratio))
    exp_clamped = tl.minimum(tl.maximum(exp_f, -127.0), 127.0)
    exp_i = tl.where(bmax > 0.0, exp_clamped.to(tl.int32), 0)
    ue8m0 = (exp_i + 127).to(tl.uint8)
    inv_scale = tl.where(bmax > 0.0, tl.exp2(-exp_i.to(tl.float32)), 0.0)
    q = (vals * inv_scale).to(tl.float8e4nv)
    tl.store(out_q_ptr + base + offs, q)

    if PER_ROW_SWIZZLE:
        swizzle_row_base = row * ROW_SWIZZLE_STRIDE
        r_tile = 0
        r_q = 0
        r_m = 0
    else:
        swizzle_row_base = 0
        r_tile = row // 128
        r_in = row % 128
        r_q = r_in // 32
        r_m = r_in % 32
    c_tile = blk // 4
    c_m = blk % 4
    swizzle_idx = swizzle_row_base + ((((r_tile * C_TILES + c_tile) * 32 + r_m) * 4 + r_q) * 4 + c_m)
    tl.store(out_s_ptr + swizzle_idx, ue8m0)


def quantize_nvfp4_activations(x: torch.Tensor, *, per_row_swizzle: bool = False):
    """Quantize 2D activations [M, K] to NVFP4 (float4_e2m1fn_x2) + SWIZZLE_32_4_4 scales + global_scale [M, 1]."""
    x = x.contiguous()
    rows, k = x.shape
    if k % 16:
        raise ValueError(f"NVFP4 activation K dimension ({k}) must be a multiple of 16.")
    k_blocks = k // 16
    c_tiles = (k_blocks + 3) // 4
    c_pad = c_tiles * 4
    token_amax = x.abs().amax(dim=-1).float()
    out_global = torch.where(token_amax > 0.0, token_amax / (6.0 * 448.0), torch.ones_like(token_amax))
    out_q = torch.empty((rows, k // 2), dtype=torch.uint8, device=x.device)
    if per_row_swizzle:
        row_stride = 128 * c_pad
        out_s = torch.zeros((rows, row_stride), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        r_pad = (rows + 127) // 128 * 128
        row_stride = 0
        out_s = torch.zeros((r_pad * c_pad,), dtype=torch.float8_e4m3fn, device=x.device)
    _quantize_nvfp4_kernel[(rows, k_blocks)](
        x, out_global, out_q, out_s,
        K=k, C_TILES=c_tiles,
        PER_ROW_SWIZZLE=per_row_swizzle, ROW_SWIZZLE_STRIDE=row_stride,
    )
    return out_q.view(torch.float4_e2m1fn_x2), out_s, out_global.unsqueeze(-1)


def quantize_mxfp8_activations(x: torch.Tensor, *, per_row_swizzle: bool = False):
    """Quantize 2D activations [M, K] to MXFP8 (float8_e4m3fn) + SWIZZLE_32_4_4 UE8M0 scales."""
    x = x.contiguous()
    rows, k = x.shape
    if k % 32:
        raise ValueError(f"MXFP8 activation K dimension ({k}) must be a multiple of 32.")
    k_blocks = k // 32
    c_tiles = (k_blocks + 3) // 4
    c_pad = c_tiles * 4
    out_q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    if per_row_swizzle:
        row_stride = 128 * c_pad
        out_s_u8 = torch.zeros((rows, row_stride), dtype=torch.uint8, device=x.device)
    else:
        r_pad = (rows + 127) // 128 * 128
        row_stride = 0
        out_s_u8 = torch.zeros((r_pad * c_pad,), dtype=torch.uint8, device=x.device)
    _quantize_mxfp8_kernel[(rows, k_blocks)](
        x, out_q, out_s_u8,
        K=k, C_TILES=c_tiles,
        PER_ROW_SWIZZLE=per_row_swizzle, ROW_SWIZZLE_STRIDE=row_stride,
    )
    return out_q, out_s_u8.view(torch.float8_e8m0fnu)


def nvfp4_scaled_mm(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    x_global: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_factor: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Hardware Blackwell NVFP4 matmul: x @ w.T with 1x16 FP8 block scales and outer amax factors."""
    out = F.scaled_mm(
        x_q, w_q.t(),
        x_s, ScalingType.BlockWise1x16,
        w_s, ScalingType.BlockWise1x16,
        SwizzleType.SWIZZLE_32_4_4, SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.float32,
    )
    out = out * (x_global * w_factor)
    return out if output_dtype == torch.float32 else out.to(output_dtype)


def mxfp8_scaled_mm(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Hardware Blackwell MXFP8 matmul: x @ w.T with 1x32 UE8M0 block scales."""
    return F.scaled_mm(
        x_q, w_q.t(),
        x_s, ScalingType.BlockWise1x32,
        w_s, ScalingType.BlockWise1x32,
        SwizzleType.SWIZZLE_32_4_4, SwizzleType.SWIZZLE_32_4_4,
        output_dtype=output_dtype,
    )


@triton.jit
def _e2m1_decode(code):
    """Bit-exact IEEE-754 FP4 E2M1 -> FP32 decode via integer bit manipulation."""
    c = code.to(tl.uint32)
    sign = (c & 8) << 28
    exp = (c >> 1) & 3
    man = c & 1
    normal = ((exp + 126) << 23) | (man << 22)
    sub = man * 0x3F000000
    bits = sign | tl.where(exp > 0, normal, sub)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _swizzle_32_4_4_offset(row, col, c_tiles):
    r_tile = row // 128
    r_in = row % 128
    r_q = r_in // 32
    r_m = r_in % 32
    c_tile = col // 4
    c_m = col % 4
    return (((r_tile * c_tiles + c_tile) * 32 + r_m) * 4 + r_q) * 4 + c_m


@triton.jit
def _nvfp4_gate_up_batched_kernel(
    x_ptr, w_ptr, s_ptr, factor_ptr, idx_ptr, act_ptr,
    H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Fused NVFP4 gate+up+SoftcappedSwiGLU for M=1 decode & tiny batches (zero sync, CUDA-Graph safe)."""
    row_block = tl.program_id(0)
    token_slot = tl.program_id(1)
    token = token_slot // TOP_K
    expert = tl.load(idx_ptr + token_slot).to(tl.int64)
    factor = tl.load(factor_ptr + expert).to(tl.float32)

    rows = row_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos = tl.arange(0, 128)  # 128 packed bytes = 256 FP4 values = 16 scale blocks
    half_h: tl.constexpr = H // 2
    x_row_base = token * H
    w_expert_base = expert * (2 * I) * half_h
    s_expert_base = expert * S_STRIDE

    gate_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_blk in range(0, H // 256):
        x_base = x_row_base + k_blk * 256
        x_ev = tl.load(x_ptr + x_base + pos * 2).to(tl.float32)
        x_od = tl.load(x_ptr + x_base + pos * 2 + 1).to(tl.float32)
        sc_cols = k_blk * 16 + tl.arange(0, 16)
        g_sc16 = tl.load(s_ptr + s_expert_base + _swizzle_32_4_4_offset(rows[:, None], sc_cols[None, :], C_TILES)).to(tl.float32)
        u_sc16 = tl.load(s_ptr + s_expert_base + _swizzle_32_4_4_offset((rows + I)[:, None], sc_cols[None, :], C_TILES)).to(tl.float32)
        g_sc = tl.reshape(tl.broadcast_to(g_sc16[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
        u_sc = tl.reshape(tl.broadcast_to(u_sc16[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
        gb = tl.load(w_ptr + w_expert_base + rows[:, None] * half_h + k_blk * 128 + pos[None, :]).to(tl.uint32)
        ub = tl.load(w_ptr + w_expert_base + (rows + I)[:, None] * half_h + k_blk * 128 + pos[None, :]).to(tl.uint32)
        gate_acc += tl.sum((_e2m1_decode(gb & 15) * x_ev[None, :] + _e2m1_decode((gb >> 4) & 15) * x_od[None, :]) * g_sc, axis=1)
        up_acc += tl.sum((_e2m1_decode(ub & 15) * x_ev[None, :] + _e2m1_decode((ub >> 4) & 15) * x_od[None, :]) * u_sc, axis=1)

    gate = (gate_acc * factor).to(tl.bfloat16).to(tl.float32)
    up = (up_acc * factor).to(tl.bfloat16).to(tl.float32)
    act = (4.0 * libdevice.tanh(gate / 4.0)) * tl.sigmoid(gate) * (25.0 * libdevice.tanh(up / 25.0))
    tl.store(act_ptr + token_slot * I + rows, act)


@triton.jit
def _nvfp4_down_reduce_batched_kernel(
    act_ptr, w_ptr, s_ptr, factor_ptr, idx_ptr, rw_ptr, out_ptr,
    H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Fused NVFP4 down projection + top-k weighted reduction for M=1 decode & tiny batches."""
    row_block = tl.program_id(0)
    token = tl.program_id(1)
    rows = row_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos = tl.arange(0, 64)  # 64 packed bytes = 128 FP4 values = 8 scale blocks
    half_i: tl.constexpr = I // 2
    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    tok_slot_base = token * TOP_K

    for slot in range(0, TOP_K):
        token_slot = tok_slot_base + slot
        expert = tl.load(idx_ptr + token_slot).to(tl.int64)
        rw = tl.load(rw_ptr + token_slot).to(tl.float32)
        factor = tl.load(factor_ptr + expert).to(tl.float32)
        w_expert_base = expert * H * half_i
        s_expert_base = expert * S_STRIDE
        act_slot_base = token_slot * I
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k_blk in range(0, I // 128):
            a_base = act_slot_base + k_blk * 128
            a_ev = tl.load(act_ptr + a_base + pos * 2).to(tl.float32)
            a_od = tl.load(act_ptr + a_base + pos * 2 + 1).to(tl.float32)
            sc_cols = k_blk * 8 + tl.arange(0, 8)
            sc8 = tl.load(s_ptr + s_expert_base + _swizzle_32_4_4_offset(rows[:, None], sc_cols[None, :], C_TILES)).to(tl.float32)
            sc = tl.reshape(tl.broadcast_to(sc8[:, :, None], (BLOCK_N, 8, 8)), (BLOCK_N, 64))
            b = tl.load(w_ptr + w_expert_base + rows[:, None] * half_i + k_blk * 64 + pos[None, :]).to(tl.uint32)
            acc += tl.sum((_e2m1_decode(b & 15) * a_ev[None, :] + _e2m1_decode((b >> 4) & 15) * a_od[None, :]) * sc, axis=1)
        # Round each expert output to BF16 before weighting, like the reference and the prefill path.
        total += (acc * factor).to(tl.bfloat16).to(tl.float32) * rw
    tl.store(out_ptr + token * H + rows, total)


@triton.jit
def _mxfp8_gate_up_batched_kernel(
    x_ptr, w_ptr, s_ptr, idx_ptr, act_ptr,
    H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Fused MXFP8 gate+up+SoftcappedSwiGLU for M=1 decode & tiny batches."""
    row_block = tl.program_id(0)
    token_slot = tl.program_id(1)
    token = token_slot // TOP_K
    expert = tl.load(idx_ptr + token_slot).to(tl.int64)

    rows = row_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos = tl.arange(0, 256)  # 256 FP8 elements = 8 UE8M0 blocks of 32
    x_row_base = token * H
    w_expert_base = expert * (2 * I) * H
    s_expert_base = expert * S_STRIDE

    gate_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_blk in range(0, H // 256):
        x_base = k_blk * 256
        xv = tl.load(x_ptr + x_row_base + x_base + pos).to(tl.float32)
        sc_cols = k_blk * 8 + tl.arange(0, 8)
        g_u8 = tl.load(s_ptr + s_expert_base + _swizzle_32_4_4_offset(rows[:, None], sc_cols[None, :], C_TILES)).to(tl.uint32)
        u_u8 = tl.load(s_ptr + s_expert_base + _swizzle_32_4_4_offset((rows + I)[:, None], sc_cols[None, :], C_TILES)).to(tl.uint32)
        g_sc = tl.reshape(tl.broadcast_to((g_u8 << 23).to(tl.float32, bitcast=True)[:, :, None], (BLOCK_N, 8, 32)), (BLOCK_N, 256))
        u_sc = tl.reshape(tl.broadcast_to((u_u8 << 23).to(tl.float32, bitcast=True)[:, :, None], (BLOCK_N, 8, 32)), (BLOCK_N, 256))
        gw = tl.load(w_ptr + w_expert_base + rows[:, None] * H + x_base + pos[None, :]).to(tl.float32)
        uw = tl.load(w_ptr + w_expert_base + (rows + I)[:, None] * H + x_base + pos[None, :]).to(tl.float32)
        gate_acc += tl.sum(gw * g_sc * xv[None, :], axis=1)
        up_acc += tl.sum(uw * u_sc * xv[None, :], axis=1)

    gate = gate_acc.to(tl.bfloat16).to(tl.float32)
    up = up_acc.to(tl.bfloat16).to(tl.float32)
    act = (4.0 * libdevice.tanh(gate / 4.0)) * tl.sigmoid(gate) * (25.0 * libdevice.tanh(up / 25.0))
    tl.store(act_ptr + token_slot * I + rows, act)


@triton.jit
def _mxfp8_down_reduce_batched_kernel(
    act_ptr, w_ptr, s_ptr, idx_ptr, rw_ptr, out_ptr,
    H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Fused MXFP8 down projection + top-k weighted reduction for M=1 decode & tiny batches."""
    row_block = tl.program_id(0)
    token = tl.program_id(1)
    rows = row_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos = tl.arange(0, 128)  # 128 FP8 elements = 4 UE8M0 blocks of 32
    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    tok_slot_base = token * TOP_K

    for slot in range(0, TOP_K):
        token_slot = tok_slot_base + slot
        expert = tl.load(idx_ptr + token_slot).to(tl.int64)
        rw = tl.load(rw_ptr + token_slot).to(tl.float32)
        w_expert_base = expert * H * I
        s_expert_base = expert * S_STRIDE
        act_slot_base = token_slot * I
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k_blk in range(0, I // 128):
            a_base = k_blk * 128
            av = tl.load(act_ptr + act_slot_base + a_base + pos).to(tl.float32)
            sc_cols = k_blk * 4 + tl.arange(0, 4)
            s_u8 = tl.load(s_ptr + s_expert_base + _swizzle_32_4_4_offset(rows[:, None], sc_cols[None, :], C_TILES)).to(tl.uint32)
            sc = tl.reshape(tl.broadcast_to((s_u8 << 23).to(tl.float32, bitcast=True)[:, :, None], (BLOCK_N, 4, 32)), (BLOCK_N, 128))
            w = tl.load(w_ptr + w_expert_base + rows[:, None] * I + a_base + pos[None, :]).to(tl.float32)
            acc += tl.sum(w * sc * av[None, :], axis=1)
        total += acc.to(tl.bfloat16).to(tl.float32) * rw
    tl.store(out_ptr + token * H + rows, total)


@triton.jit
def _e2m1x2_scaled_f16(packed, scale2):
    """Hardware-convert packed E2M1x2 bytes to FP16 pairs and multiply by an FP16x2 block scale.

    Every NVFP4 value times its E4M3 block scale is exactly representable in FP16, so the
    in-register dequantization is lossless. Nothing is written back to memory.
    """
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 t; .reg .b32 r; cvt.u8.u32 t, $2; cvt.rn.f16x2.e2m1x2 r, t; mul.rn.f16x2 r, r, $3; mov.b32 {$0, $1}, r; }",
        constraints="=h,=h,r,r", args=[packed, scale2], dtype=(tl.float16, tl.float16), is_pure=True, pack=1)


@triton.jit
def _f16x2_scales(s_ptr, rows, cols, C_TILES: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Load E4M3 1x16 block scales as duplicated FP16x2 words broadcast across their 8 packed bytes."""
    sc = tl.load(s_ptr + _swizzle_32_4_4_offset(rows[:, None], cols[None, :], C_TILES))
    bits = sc.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
    pair = bits | (bits << 16)
    return tl.reshape(tl.broadcast_to(pair[:, :, None], (BLOCK_N, BLOCK_K // 16, 8)), (BLOCK_N, BLOCK_K // 2))


@triton.jit
def _e8m0_scales(s_ptr, rows, cols, C_TILES: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Load UE8M0 1x32 block scales as FP32 powers of two broadcast across their 32 elements."""
    u8 = tl.load(s_ptr + _swizzle_32_4_4_offset(rows[:, None], cols[None, :], C_TILES)).to(tl.uint32)
    sc = (u8 << 23).to(tl.float32, bitcast=True)
    return tl.reshape(tl.broadcast_to(sc[:, :, None], (BLOCK_N, BLOCK_K // 32, 32)), (BLOCK_N, BLOCK_K))


@triton.jit
def _expert_tile(tid, tile_cum_ptr, seg_start_ptr, seg_end_ptr, E: tl.constexpr, BLOCK_M: tl.constexpr):
    """Map a flat tile id to (expert, sorted-slot range) entirely on the GPU (no host sync)."""
    cum = tl.load(tile_cum_ptr + tl.arange(0, E))
    expert = tl.sum((cum <= tid).to(tl.int32), axis=0)
    safe = tl.minimum(expert, E - 1)
    prev = tl.where(safe > 0, tl.load(tile_cum_ptr + tl.maximum(safe - 1, 0)), 0)
    m_start = tl.load(seg_start_ptr + safe) + (tid - prev) * BLOCK_M
    m_end = tl.minimum(m_start + BLOCK_M, tl.load(seg_end_ptr + safe))
    m_end = tl.where(expert < E, m_end, m_start)
    return safe.to(tl.int64), m_start, m_end


@triton.jit
def _softcapped_swiglu(gate_acc, up_acc, factor):
    gate = (gate_acc * factor).to(tl.bfloat16).to(tl.float32)
    up = (up_acc * factor).to(tl.bfloat16).to(tl.float32)
    act = (4.0 * libdevice.tanh(gate / 4.0)) * tl.sigmoid(gate) * (25.0 * libdevice.tanh(up / 25.0))
    return act.to(tl.bfloat16)


@triton.jit
def _nvfp4_grouped_gate_up_kernel(
    x_ptr, w_ptr, s_ptr, factor_ptr, tile_cum_ptr, seg_start_ptr, seg_end_ptr, order_ptr, act_ptr,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, TOP_K: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped NVFP4 gate+up+SoftcappedSwiGLU with hardware FP4 dequantization and FP16 tensor cores."""
    n_blk = tl.program_id(0)
    expert, m_start, m_end = _expert_tile(tl.program_id(1), tile_cum_ptr, seg_start_ptr, seg_end_ptr, E, BLOCK_M)
    if m_start >= m_end:
        return
    m_offs = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offs < m_end
    tok = (tl.load(order_ptr + m_offs, mask=m_mask, other=0) // TOP_K).to(tl.int64)
    rows = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    half_h: tl.constexpr = H // 2
    w_base = w_ptr + expert * (2 * I) * half_h
    s_base = s_ptr + expert * S_STRIDE
    kx = tl.arange(0, BLOCK_K)
    kb = tl.arange(0, BLOCK_K // 2)
    ks = tl.arange(0, BLOCK_K // 16)
    gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        x = tl.load(x_ptr + tok[:, None] * H + k0 + kx[None, :], mask=m_mask[:, None], other=0.0)
        # BF16 -> FP16 is exact within FP16 range; clamp guards against overflow to inf.
        x = tl.minimum(tl.maximum(x.to(tl.float32), -65504.0), 65504.0).to(tl.float16)
        gs = _f16x2_scales(s_base, rows, k0 // 16 + ks, C_TILES, BLOCK_N, BLOCK_K)
        us = _f16x2_scales(s_base, rows + I, k0 // 16 + ks, C_TILES, BLOCK_N, BLOCK_K)
        gb = tl.load(w_base + rows[:, None] * half_h + k0 // 2 + kb[None, :]).to(tl.uint32)
        ub = tl.load(w_base + (rows + I)[:, None] * half_h + k0 // 2 + kb[None, :]).to(tl.uint32)
        g_lo, g_hi = _e2m1x2_scaled_f16(gb, gs)
        u_lo, u_hi = _e2m1x2_scaled_f16(ub, us)
        gate_acc = tl.dot(x, tl.trans(tl.interleave(g_lo, g_hi)), gate_acc)
        up_acc = tl.dot(x, tl.trans(tl.interleave(u_lo, u_hi)), up_acc)
    act = _softcapped_swiglu(gate_acc, up_acc, tl.load(factor_ptr + expert).to(tl.float32))
    # Rounded to BF16 like the reference, then stored as FP16 (exact: |act| <= 100) for the down projection.
    tl.store(act_ptr + m_offs[:, None] * I + rows[None, :], act.to(tl.float32).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _nvfp4_grouped_down_kernel(
    act_ptr, w_ptr, s_ptr, factor_ptr, tile_cum_ptr, seg_start_ptr, seg_end_ptr, order_ptr, out_ptr,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped NVFP4 down projection writing each slot's BF16 expert output back in unsorted slot order."""
    n_blk = tl.program_id(0)
    expert, m_start, m_end = _expert_tile(tl.program_id(1), tile_cum_ptr, seg_start_ptr, seg_end_ptr, E, BLOCK_M)
    if m_start >= m_end:
        return
    m_offs = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offs < m_end
    slot = tl.load(order_ptr + m_offs, mask=m_mask, other=0).to(tl.int64)
    rows = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    half_i: tl.constexpr = I // 2
    w_base = w_ptr + expert * H * half_i
    s_base = s_ptr + expert * S_STRIDE
    kx = tl.arange(0, BLOCK_K)
    kb = tl.arange(0, BLOCK_K // 2)
    ks = tl.arange(0, BLOCK_K // 16)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, I, BLOCK_K):
        a = tl.load(act_ptr + m_offs[:, None] * I + k0 + kx[None, :], mask=m_mask[:, None], other=0.0)
        sc = _f16x2_scales(s_base, rows, k0 // 16 + ks, C_TILES, BLOCK_N, BLOCK_K)
        b = tl.load(w_base + rows[:, None] * half_i + k0 // 2 + kb[None, :]).to(tl.uint32)
        lo, hi = _e2m1x2_scaled_f16(b, sc)
        acc = tl.dot(a, tl.trans(tl.interleave(lo, hi)), acc)
    factor = tl.load(factor_ptr + expert).to(tl.float32)
    # The reference rounds each expert output to BF16 before applying the routing weight.
    tl.store(out_ptr + slot[:, None] * H + rows[None, :], (acc * factor).to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _mxfp8_grouped_gate_up_kernel(
    x_ptr, w_ptr, s_ptr, tile_cum_ptr, seg_start_ptr, seg_end_ptr, order_ptr, act_ptr,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, TOP_K: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped MXFP8 gate+up+SoftcappedSwiGLU; E4M3 x power-of-two scale is exact in BF16."""
    n_blk = tl.program_id(0)
    expert, m_start, m_end = _expert_tile(tl.program_id(1), tile_cum_ptr, seg_start_ptr, seg_end_ptr, E, BLOCK_M)
    if m_start >= m_end:
        return
    m_offs = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offs < m_end
    tok = (tl.load(order_ptr + m_offs, mask=m_mask, other=0) // TOP_K).to(tl.int64)
    rows = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_ptr + expert * (2 * I) * H
    s_base = s_ptr + expert * S_STRIDE
    kx = tl.arange(0, BLOCK_K)
    ks = tl.arange(0, BLOCK_K // 32)
    gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        x = tl.load(x_ptr + tok[:, None] * H + k0 + kx[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        gs = _e8m0_scales(s_base, rows, k0 // 32 + ks, C_TILES, BLOCK_N, BLOCK_K)
        us = _e8m0_scales(s_base, rows + I, k0 // 32 + ks, C_TILES, BLOCK_N, BLOCK_K)
        gw = (tl.load(w_base + rows[:, None] * H + k0 + kx[None, :]).to(tl.float32) * gs).to(tl.bfloat16)
        uw = (tl.load(w_base + (rows + I)[:, None] * H + k0 + kx[None, :]).to(tl.float32) * us).to(tl.bfloat16)
        gate_acc = tl.dot(x, tl.trans(gw), gate_acc)
        up_acc = tl.dot(x, tl.trans(uw), up_acc)
    act = _softcapped_swiglu(gate_acc, up_acc, 1.0)
    tl.store(act_ptr + m_offs[:, None] * I + rows[None, :], act, mask=m_mask[:, None])


@triton.jit
def _mxfp8_grouped_down_kernel(
    act_ptr, w_ptr, s_ptr, tile_cum_ptr, seg_start_ptr, seg_end_ptr, order_ptr, out_ptr,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    S_STRIDE: tl.constexpr, C_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped MXFP8 down projection writing each slot's BF16 expert output in unsorted slot order."""
    n_blk = tl.program_id(0)
    expert, m_start, m_end = _expert_tile(tl.program_id(1), tile_cum_ptr, seg_start_ptr, seg_end_ptr, E, BLOCK_M)
    if m_start >= m_end:
        return
    m_offs = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offs < m_end
    slot = tl.load(order_ptr + m_offs, mask=m_mask, other=0).to(tl.int64)
    rows = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_ptr + expert * H * I
    s_base = s_ptr + expert * S_STRIDE
    kx = tl.arange(0, BLOCK_K)
    ks = tl.arange(0, BLOCK_K // 32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, I, BLOCK_K):
        a = tl.load(act_ptr + m_offs[:, None] * I + k0 + kx[None, :], mask=m_mask[:, None], other=0.0)
        sc = _e8m0_scales(s_base, rows, k0 // 32 + ks, C_TILES, BLOCK_N, BLOCK_K)
        w = (tl.load(w_base + rows[:, None] * I + k0 + kx[None, :]).to(tl.float32) * sc).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(out_ptr + slot[:, None] * H + rows[None, :], acc.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _combine_slots_kernel(slots_ptr, rw_ptr, out_ptr, H: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    """out[t] = sum_k rw[t, k] * slot_out[t, k] in FP32 (deterministic gather, no atomics)."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(TOP_K):
        weight = tl.load(rw_ptr + tok * TOP_K + k).to(tl.float32)
        total += weight * tl.load(slots_ptr + (tok * TOP_K + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + tok * H + cols, total, mask=mask)


def _grouped_config(num_slots: int, num_experts: int):
    """Tile shape (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages) tuned on the RTX Spark N1X (sm_121)."""
    avg = num_slots / num_experts
    if avg <= 24:
        return 16, 128, 64, 4, 2
    if avg <= 96:
        return 32, 128, 64, 4, 2
    return 64, 64, 64, 4, 2


def _routing_tiles(indices: torch.Tensor, num_experts: int, block_m: int):
    """Sort routed slots by expert and build per-expert tile prefix sums without a device-to-host sync."""
    flat = indices.reshape(-1)
    order = torch.argsort(flat, stable=True).to(torch.int32)
    counts = torch.zeros(num_experts, dtype=torch.int32, device=flat.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    seg_end = torch.cumsum(counts, 0, dtype=torch.int32)
    seg_start = seg_end - counts
    tile_cum = torch.cumsum((counts + block_m - 1) // block_m, 0, dtype=torch.int32)
    # sum(ceil(count / B)) <= ceil(slots / B) + E, so this grid always covers every tile.
    max_tiles = triton.cdiv(flat.numel(), block_m) + num_experts
    return order, tile_cum, seg_start, seg_end, max_tiles


def _combine_slots(slots, routing_weights, num_tokens, hidden_dim, top_k, dtype):
    out = torch.empty((num_tokens, hidden_dim), dtype=dtype, device=slots.device)
    _combine_slots_kernel[(num_tokens, triton.cdiv(hidden_dim, 1024))](
        slots, routing_weights.contiguous(), out, H=hidden_dim, TOP_K=top_k, BLOCK=1024)
    return out


def prefill_nvfp4_experts_grouped(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    routing_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_factor: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_factor: torch.Tensor,
    intermediate_dim: int,
    num_experts: int,
) -> torch.Tensor:
    """Sync-free grouped Tensor-Core NVFP4 MoE forward across all routed experts for prefill."""
    hidden_states = hidden_states.contiguous()
    num_tokens, hidden_dim = hidden_states.shape
    top_k = indices.shape[-1]
    num_slots = num_tokens * top_k
    block_m, block_n, block_k, warps, stages = _grouped_config(num_slots, num_experts)
    order, tile_cum, seg_start, seg_end, max_tiles = _routing_tiles(indices, num_experts, block_m)
    act = torch.empty((num_slots, intermediate_dim), dtype=torch.float16, device=hidden_states.device)
    slots = torch.empty((num_slots, hidden_dim), dtype=torch.bfloat16, device=hidden_states.device)
    _nvfp4_grouped_gate_up_kernel[(intermediate_dim // block_n, max_tiles)](
        hidden_states, w13_weight.view(torch.uint8), w13_scale, w13_factor,
        tile_cum, seg_start, seg_end, order, act,
        H=hidden_dim, I=intermediate_dim, E=num_experts, TOP_K=top_k,
        S_STRIDE=w13_scale.shape[1], C_TILES=triton.cdiv(hidden_dim // 16, 4),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, num_stages=stages,
    )
    _nvfp4_grouped_down_kernel[(hidden_dim // block_n, max_tiles)](
        act, w2_weight.view(torch.uint8), w2_scale, w2_factor,
        tile_cum, seg_start, seg_end, order, slots,
        H=hidden_dim, I=intermediate_dim, E=num_experts,
        S_STRIDE=w2_scale.shape[1], C_TILES=triton.cdiv(intermediate_dim // 16, 4),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, num_stages=stages,
    )
    return _combine_slots(slots, routing_weights, num_tokens, hidden_dim, top_k, hidden_states.dtype)


def prefill_mxfp8_experts_grouped(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    routing_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    intermediate_dim: int,
    num_experts: int,
) -> torch.Tensor:
    """Sync-free grouped Tensor-Core MXFP8 MoE forward across all routed experts for prefill."""
    hidden_states = hidden_states.contiguous()
    num_tokens, hidden_dim = hidden_states.shape
    top_k = indices.shape[-1]
    num_slots = num_tokens * top_k
    block_m, block_n, block_k, warps, stages = _grouped_config(num_slots, num_experts)
    order, tile_cum, seg_start, seg_end, max_tiles = _routing_tiles(indices, num_experts, block_m)
    act = torch.empty((num_slots, intermediate_dim), dtype=torch.bfloat16, device=hidden_states.device)
    slots = torch.empty((num_slots, hidden_dim), dtype=torch.bfloat16, device=hidden_states.device)
    _mxfp8_grouped_gate_up_kernel[(intermediate_dim // block_n, max_tiles)](
        hidden_states, w13_weight, w13_scale.view(torch.uint8),
        tile_cum, seg_start, seg_end, order, act,
        H=hidden_dim, I=intermediate_dim, E=num_experts, TOP_K=top_k,
        S_STRIDE=w13_scale.shape[1], C_TILES=triton.cdiv(hidden_dim // 32, 4),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, num_stages=stages,
    )
    _mxfp8_grouped_down_kernel[(hidden_dim // block_n, max_tiles)](
        act, w2_weight, w2_scale.view(torch.uint8),
        tile_cum, seg_start, seg_end, order, slots,
        H=hidden_dim, I=intermediate_dim, E=num_experts,
        S_STRIDE=w2_scale.shape[1], C_TILES=triton.cdiv(intermediate_dim // 32, 4),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, num_stages=stages,
    )
    return _combine_slots(slots, routing_weights, num_tokens, hidden_dim, top_k, hidden_states.dtype)


def decode_nvfp4_experts_fused(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    routing_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_factor: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_factor: torch.Tensor,
    intermediate_dim: int,
) -> torch.Tensor:
    """Zero-sync 2-kernel fused NVFP4 MoE forward directly on packed weights for M=1 decode."""
    hidden_states = hidden_states.contiguous()
    indices = indices.contiguous()
    routing_weights = routing_weights.contiguous()
    num_tokens, hidden_dim = hidden_states.shape
    top_k = indices.shape[-1]
    block_n = 4
    act = torch.empty((num_tokens * top_k, intermediate_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    out = torch.empty((num_tokens, hidden_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    w13_c_tiles = ((hidden_dim // 16) + 3) // 4
    w2_c_tiles = ((intermediate_dim // 16) + 3) // 4
    _nvfp4_gate_up_batched_kernel[(intermediate_dim // block_n, num_tokens * top_k)](
        hidden_states, w13_weight.view(torch.uint8), w13_scale, w13_factor, indices.view(-1), act,
        H=hidden_dim, I=intermediate_dim, TOP_K=top_k,
        S_STRIDE=w13_scale.shape[1], C_TILES=w13_c_tiles, BLOCK_N=block_n, num_warps=2,
    )
    _nvfp4_down_reduce_batched_kernel[(hidden_dim // block_n, num_tokens)](
        act, w2_weight.view(torch.uint8), w2_scale, w2_factor, indices.view(-1), routing_weights.view(-1), out,
        H=hidden_dim, I=intermediate_dim, TOP_K=top_k,
        S_STRIDE=w2_scale.shape[1], C_TILES=w2_c_tiles, BLOCK_N=block_n, num_warps=2,
    )
    return out


def decode_mxfp8_experts_fused(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    routing_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    intermediate_dim: int,
) -> torch.Tensor:
    """Zero-sync 2-kernel fused MXFP8 MoE forward directly on packed weights for M=1 decode."""
    hidden_states = hidden_states.contiguous()
    indices = indices.contiguous()
    routing_weights = routing_weights.contiguous()
    num_tokens, hidden_dim = hidden_states.shape
    top_k = indices.shape[-1]
    block_n = 4
    act = torch.empty((num_tokens * top_k, intermediate_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    out = torch.empty((num_tokens, hidden_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    w13_c_tiles = ((hidden_dim // 32) + 3) // 4
    w2_c_tiles = ((intermediate_dim // 32) + 3) // 4
    _mxfp8_gate_up_batched_kernel[(intermediate_dim // block_n, num_tokens * top_k)](
        hidden_states, w13_weight, w13_scale.view(torch.uint8), indices.view(-1), act,
        H=hidden_dim, I=intermediate_dim, TOP_K=top_k,
        S_STRIDE=w13_scale.shape[1], C_TILES=w13_c_tiles, BLOCK_N=block_n, num_warps=4,
    )
    _mxfp8_down_reduce_batched_kernel[(hidden_dim // block_n, num_tokens)](
        act, w2_weight, w2_scale.view(torch.uint8), indices.view(-1), routing_weights.view(-1), out,
        H=hidden_dim, I=intermediate_dim, TOP_K=top_k,
        S_STRIDE=w2_scale.shape[1], C_TILES=w2_c_tiles, BLOCK_N=block_n, num_warps=4,
    )
    return out
