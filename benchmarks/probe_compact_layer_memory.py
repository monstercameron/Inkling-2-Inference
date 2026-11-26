"""Load one layer's quantized experts to study memory, not full inference.

Run explicitly with `python -m benchmarks.probe_compact_layer_memory`. It
stops between 8 MiB chunks if available Windows memory drops below 10 GiB.
"""

import gc
import threading

import torch
from gguf import GGUFReader

from inkling_server.errors import ModelLoadCancelled
from inkling_server.quantization import read_file_gpu
from inkling_server.settings import LoadSettings
from inkling_server.system_memory import system_memory


MIN_FREE_GIB = 10.0


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    initial = system_memory()
    if initial is None or initial["physical_available_gib"] < MIN_FREE_GIB:
        raise RuntimeError("Windows memory headroom is unavailable or below 10 GiB")
    path = LoadSettings().model_path
    reader = GGUFReader(path)
    names = ("blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight")
    sources = [next(tensor for tensor in reader.tensors if tensor.name == name) for name in names]
    cancel = threading.Event()
    lowest = initial["physical_available_gib"]
    resident = []

    def monitor(_):
        nonlocal lowest
        memory = system_memory()
        if memory is None:
            cancel.set()
            return
        lowest = min(lowest, memory["physical_available_gib"])
        if memory["physical_available_gib"] < MIN_FREE_GIB:
            cancel.set()

    print(f"Before: {initial}", flush=True)
    try:
        with open(path, "rb", buffering=0) as file:
            for source in sources:
                tensor = read_file_gpu(file, source.data_offset, source.n_bytes, cancel=cancel, progress=monitor)
                resident.append(tensor)
                for offset in (0, source.n_bytes - 1024):
                    file.seek(source.data_offset + offset)
                    if tensor[offset:offset + 1024].cpu().numpy().tobytes() != file.read(1024):
                        raise AssertionError(f"GPU copy differs from {source.name}")
                print(f"Loaded {source.name}: {source.n_bytes / 2**20:.1f} MiB; "
                      f"Windows {system_memory()}", flush=True)
        print(f"Lowest Windows available: {lowest:.2f} GiB; "
              f"PyTorch GPU allocation: {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    finally:
        resident.clear()
        if "tensor" in locals():
            del tensor
        gc.collect()
        torch.cuda.empty_cache()
    if cancel.is_set():
        raise ModelLoadCancelled("Stopped the probe because Windows memory headroom fell below 10 GiB")
    print(f"After release: {system_memory()}", flush=True)


if __name__ == "__main__":
    main()
