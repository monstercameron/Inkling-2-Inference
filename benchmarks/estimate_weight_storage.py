"""Estimate GPU weight payloads from GGUF metadata without loading the model.

The compact figure is hypothetical: that path is not enabled in the server.
Runtime buffers, allocator overhead, cache, and system-memory residency are
not included.
"""

from collections import defaultdict

from gguf import GGUFReader

from inkling_server.quantization import BLOCK_FORMATS
from inkling_server.settings import LoadSettings


def main():
    settings = LoadSettings()
    reader = GGUFReader(settings.model_path)
    sizes = defaultdict(int)
    for tensor in reader.tensors:
        kind = int(tensor.tensor_type)
        group = "experts" if tensor.name.endswith(("ffn_gate_up_exps.weight", "ffn_down_exps.weight")) else "other"
        sizes[group + "_raw"] += tensor.n_bytes
        if kind in BLOCK_FORMATS:
            block_size, encoded_size = BLOCK_FORMATS[kind]
            if tensor.n_bytes % encoded_size:
                raise ValueError(f"Incomplete quantization block in {tensor.name}")
            expanded = tensor.n_bytes // encoded_size * block_size * 2
        elif kind in (0, 1):
            expanded = tensor.n_bytes
        else:
            raise ValueError(f"Unsupported text weight type {kind}")
        sizes[group + "_expanded"] += expanded
    projector = GGUFReader(settings.projector_path)
    vision_bytes = 0
    for tensor in projector.tensors:
        kind = int(tensor.tensor_type)
        if kind == 0:
            vision_bytes += tensor.n_bytes // 2
        elif kind == 30:
            vision_bytes += tensor.n_bytes
        else:
            raise ValueError(f"Unsupported projector weight type {kind}")
    gib = 1024 ** 3
    print(f"Expert weights: {sizes['experts_expanded'] / gib:.2f} GiB expanded, "
          f"{sizes['experts_raw'] / gib:.2f} GiB compact")
    print(f"Other text weights: {sizes['other_expanded'] / gib:.2f} GiB expanded")
    print(f"Projector weights: {vision_bytes / gib:.2f} GiB")
    print(f"Total weight payload: {(sizes['experts_expanded'] + sizes['other_expanded'] + vision_bytes) / gib:.2f} GiB expanded; "
          f"{(sizes['experts_raw'] + sizes['other_expanded'] + vision_bytes) / gib:.2f} GiB with compact experts")
    print("Estimates exclude transient buffers, allocator overhead, KV cache and Windows/CUDA residency effects.")


if __name__ == "__main__":
    main()
