"""GPU expansion of the GGUF tensor formats used by Inkling 2 Mini."""

import numpy as np
import torch
import triton
import triton.language as tl

from .errors import ModelLoadCancelled


@triton.jit
def _half(bits):
    return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _decode(src, dst, size: tl.constexpr, kind: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < size
    if kind == 8 or kind == 6:
        group = idx // 32
        pos = idx % 32
        if kind == 8:
            base = group * 34
        else:
            base = group * 22
        lo = tl.load(src + base, mask, 0).to(tl.uint16)
        hi = tl.load(src + base + 1, mask, 0).to(tl.uint16)
        scale = _half(lo | (hi << 8))
        if kind == 8:
            q = tl.load(src + base + 2 + pos, mask, 0).to(tl.int8).to(tl.float32)
        else:
            packed = tl.load(src + base + 6 + pos % 16, mask, 0).to(tl.int32)
            high = tl.load(src + base + 2 + pos // 8, mask, 0).to(tl.int32)
            q = (((packed >> ((pos // 16) * 4)) & 15) | (((high >> (pos % 8)) & 1) << 4)) - 16
        value = scale * q
    elif kind == 12:
        group = idx // 256
        pos = idx % 256
        base = group * 144
        d = _half(tl.load(src + base, mask, 0).to(tl.uint16) | (tl.load(src + base + 1, mask, 0).to(tl.uint16) << 8))
        m = _half(tl.load(src + base + 2, mask, 0).to(tl.uint16) | (tl.load(src + base + 3, mask, 0).to(tl.uint16) << 8))
        part = pos // 32
        slot = part % 4
        a = tl.load(src + base + 4 + slot, mask, 0).to(tl.int32)
        b = tl.load(src + base + 8 + slot, mask, 0).to(tl.int32)
        c = tl.load(src + base + 12 + slot, mask, 0).to(tl.int32)
        scale = tl.where(part < 4, a & 63, (c & 15) | ((a >> 2) & 48))
        minimum = tl.where(part < 4, b & 63, (c >> 4) | ((b >> 2) & 48))
        packed = tl.load(src + base + 16 + (part // 2) * 32 + pos % 32, mask, 0).to(tl.int32)
        q = (packed >> ((part % 2) * 4)) & 15
        value = d * scale * q - m * minimum
    else:
        group = idx // 256
        pos = idx % 256
        base = group * 210
        d = _half(tl.load(src + base + 208, mask, 0).to(tl.uint16) | (tl.load(src + base + 209, mask, 0).to(tl.uint16) << 8))
        scale = tl.load(src + base + 192 + pos // 16, mask, 0).to(tl.int8).to(tl.float32)
        part = pos // 32
        ql = tl.load(src + base + (part // 4) * 64 + (part % 2) * 32 + pos % 32, mask, 0).to(tl.int32)
        qh = tl.load(src + base + 128 + (part // 4) * 32 + pos % 32, mask, 0).to(tl.int32)
        q = ((ql >> (((part % 4) // 2) * 4)) & 15) | (((qh >> ((part % 4) * 2)) & 3) << 4)
        value = d * scale * (q - 32)
    tl.store(dst + idx, value, mask)


BLOCK_FORMATS = {6: (32, 22), 8: (32, 34), 12: (256, 144), 14: (256, 210)}


def read_file_gpu(file, offset: int, n_bytes: int, *, chunk_bytes=8 * 1024 * 1024,
                  cancel=None, progress=None) -> torch.Tensor:
    """Copy a tensor from a file to GPU memory using a bounded host buffer."""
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
                raise EOFError("The GGUF tensor ends before its declared size")
            read += size
        output[first:first + len(chunk)].copy_(torch.frombuffer(chunk, dtype=torch.uint8))
        if progress:
            progress(first + len(chunk))
    return output


def dequantize_device(data: torch.Tensor, kind: int, *, dtype=torch.bfloat16) -> torch.Tensor:
    """Expand an already GPU-resident quantized tensor."""
    block_size, encoded_size = BLOCK_FORMATS[kind]
    data = data.contiguous().view(-1)
    if data.numel() % encoded_size:
        raise ValueError("The quantized tensor does not contain whole blocks")
    size = data.numel() // encoded_size * block_size
    output = torch.empty(size, dtype=dtype, device=data.device)
    _decode[(triton.cdiv(size, 1024),)](data, output, size, kind, 1024)
    return output


def dequantize_gpu(data: np.ndarray, kind: int, *, dtype=torch.bfloat16, chunk_bytes=32 * 1024 * 1024) -> torch.Tensor:
    """Expand a memory-mapped tensor directly into GPU memory in bounded chunks."""
    block_size, encoded_size = BLOCK_FORMATS[kind]
    flat = data.reshape(-1)
    if flat.nbytes % encoded_size:
        raise ValueError("The quantized tensor does not contain whole blocks")
    blocks = flat.nbytes // encoded_size
    output = torch.empty(blocks * block_size, dtype=dtype, device="cuda")
    per_chunk = max(1, chunk_bytes // encoded_size)
    for first in range(0, blocks, per_chunk):
        count = min(per_chunk, blocks - first)
        # A bounded copy makes the source writable and avoids holding expanded weights in system RAM.
        raw = np.array(flat[first * encoded_size:(first + count) * encoded_size], dtype=np.uint8, copy=True)
        gpu_raw = torch.from_numpy(raw).to("cuda")
        dst = output[first * block_size:(first + count) * block_size]
        _decode[(triton.cdiv(count * block_size, 1024),)](gpu_raw, dst, count * block_size, kind, 1024)
    return output


def dequantize_file_gpu(file, offset: int, n_bytes: int, kind: int, *, dtype=torch.bfloat16,
                        chunk_bytes=8 * 1024 * 1024, cancel=None, progress=None) -> torch.Tensor:
    """Read quantized weights in small buffers and expand them on the GPU."""
    block_size, encoded_size = BLOCK_FORMATS[kind]
    if n_bytes % encoded_size:
        raise ValueError("The quantized tensor does not contain whole blocks")
    if cancel is not None and cancel.is_set():
        raise ModelLoadCancelled("Model loading was cancelled.")
    blocks = n_bytes // encoded_size
    output = torch.empty(blocks * block_size, dtype=dtype, device="cuda")
    per_chunk = max(1, chunk_bytes // encoded_size)
    buffer = bytearray(per_chunk * encoded_size)
    file.seek(offset)
    for first in range(0, blocks, per_chunk):
        if cancel is not None and cancel.is_set():
            # Local views can otherwise keep the large allocation alive while
            # the cancellation exception is handled by the model loader.
            output = None
            if "dst" in locals():
                dst = None
            if "gpu_raw" in locals():
                gpu_raw = None
            raise ModelLoadCancelled("Model loading was cancelled.")
        count = min(per_chunk, blocks - first)
        chunk = memoryview(buffer)[:count * encoded_size]
        read = 0
        while read < len(chunk):
            size = file.readinto(chunk[read:])
            if not size:
                raise EOFError("The GGUF tensor ends before its declared size")
            read += size
        gpu_raw = torch.frombuffer(chunk, dtype=torch.uint8).to("cuda")
        dst = output[first * block_size:(first + count) * block_size]
        _decode[(triton.cdiv(count * block_size, 1024),)](gpu_raw, dst, count * block_size, kind, 1024)
        if progress:
            progress((first + count) * encoded_size)
    return output
