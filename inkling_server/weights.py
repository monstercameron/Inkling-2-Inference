"""Load the local GGUF weights into a CUDA-resident PyTorch model."""

import numpy as np
import torch
from gguf import GGUFReader
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from .quantization import BLOCK_FORMATS, dequantize_file_gpu, read_file_gpu
from .errors import ModelLoadCancelled
from .weight_map import map_name


def _set_parameter(model, name, tensor):
    parent, _, parameter_name = name.rpartition(".")
    module = model.get_submodule(parent)
    setattr(module, parameter_name, torch.nn.Parameter(tensor, requires_grad=False))


def _read_compact_expert(file, source, expected_shape, cancel=None, progress=None):
    """Read a supported expert tensor in its packed GPU representation."""
    shape = tuple(int(n) for n in reversed(source.shape))
    if shape != tuple(expected_shape) or len(shape) != 3:
        raise ValueError(f"Unexpected expert shape for {source.name}: {shape}")
    kind = int(source.tensor_type)
    if source.name.endswith("ffn_gate_up_exps.weight"):
        allowed = (12,)
    elif source.name.endswith("ffn_down_exps.weight"):
        allowed = (6, 8)
    else:
        raise ValueError(f"Not a supported expert tensor: {source.name}")
    if kind not in allowed:
        raise ValueError(f"Unsupported compact expert format {kind} for {source.name}")
    block_size, encoded_size = BLOCK_FORMATS[kind]
    experts, rows, columns = shape
    if columns % block_size:
        raise ValueError(f"Expert rows in {source.name} do not contain whole blocks")
    packed_shape = (experts, rows, columns // block_size * encoded_size)
    if source.n_bytes != packed_shape[0] * packed_shape[1] * packed_shape[2]:
        raise ValueError(f"Unexpected compact tensor size for {source.name}")
    return read_file_gpu(file, source.data_offset, source.n_bytes, cancel=cancel,
                         progress=progress).reshape(packed_shape)


def load_text_model(path: str, progress=None, cancel=None, *, compact_experts=False):
    """Load text weights; compact experts are experimental and disabled by default."""
    reader = GGUFReader(path)
    if reader.get_field("general.architecture").contents() != "inkling2_loop":
        raise ValueError("The selected model is not an Inkling 2 loop GGUF.")
    config = Inkling2LoopTextConfig()
    required = {
        "block_count": config.num_hidden_layers,
        "embedding_length": config.hidden_size,
        "expert_count": config.n_routed_experts,
        "expert_used_count": config.num_experts_per_tok,
        "expert_feed_forward_length": config.moe_intermediate_size,
        "attention.sliding_window": config.sliding_window_size,
        "loop.start": config.loop_layer_index_start,
        "loop.end": config.loop_layer_index_end,
        "loop.count": config.loop_num_passes,
        "loop.gate_rank": config.loop_gate_rank,
    }
    for suffix, expected_value in required.items():
        field = reader.get_field("inkling2_loop." + suffix)
        if field is None or field.contents() != expected_value:
            raise ValueError(f"Unsupported model configuration for {suffix}; expected {expected_value}.")
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config)
    expected = model.state_dict()
    loaded = set()
    query_layers = set()
    loop_queries = torch.empty((12, 4, config.hidden_size), dtype=torch.float32, device="cuda")
    total_bytes = sum(int(source.n_bytes) for source in reader.tensors)
    completed_bytes = 0
    if progress:
        progress(0, total_bytes)

    with open(path, "rb", buffering=0) as file:
        for index, source in enumerate(reader.tensors):
            if cancel is not None and cancel.is_set():
                # Drop GPU references before unwinding into the service.
                model = None
                loop_queries = None
                if "value" in locals():
                    value = None
                raise ModelLoadCancelled("Model loading was cancelled.")
            target = map_name(source.name)
            if target is None or target not in expected:
                raise ValueError(f"No model parameter matches GGUF tensor {source.name}")
            kind = int(source.tensor_type)
            shape = tuple(int(n) for n in reversed(source.shape))
            is_compact = compact_experts and target.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj"))
            if is_compact:
                try:
                    value = _read_compact_expert(file, source, expected[target].shape, cancel=cancel,
                                                 progress=(lambda current: progress(completed_bytes + current, total_bytes)) if progress else None)
                except ModelLoadCancelled:
                    model = None
                    loop_queries = None
                    if "value" in locals():
                        value = None
                    raise
            elif kind in BLOCK_FORMATS:
                try:
                    value = dequantize_file_gpu(file, source.data_offset, source.n_bytes, kind, cancel=cancel,
                                                progress=(lambda current: progress(completed_bytes + current, total_bytes)) if progress else None).reshape(shape)
                except ModelLoadCancelled:
                    model = None
                    loop_queries = None
                    if "value" in locals():
                        value = None
                    raise
            elif kind in (0, 1):
                file.seek(source.data_offset)
                data = file.read(source.n_bytes)
                if len(data) != source.n_bytes:
                    raise EOFError(f"The GGUF tensor {source.name} is incomplete")
                dtype = np.float32 if kind == 0 else np.float16
                value = torch.from_numpy(np.frombuffer(data, dtype=dtype).copy().reshape(shape)).to("cuda")
            else:
                raise ValueError(f"Unsupported tensor format {source.tensor_type} in {source.name}")

            if source.name.endswith("loop_msg_query.weight"):
                layer = int(source.name.split(".")[1])
                loop_queries[layer - 6].copy_(value)
                query_layers.add(layer)
                loaded.add(target)
                completed_bytes += int(source.n_bytes)
                if progress:
                    progress(completed_bytes, total_bytes)
                continue
            if source.name.endswith("attn_rel_bias.weight"):
                value = value.T.to(torch.bfloat16).contiguous()
            elif target.endswith("sconv.static_weight"):
                value = value.T.flip(0).contiguous()
            elif target.endswith("conv1d.weight"):
                value = value.unsqueeze(1)
            elif target == "lm_head.weight":
                value = value[:config.unpadded_vocab_size]
            if not is_compact and tuple(value.shape) != tuple(expected[target].shape):
                raise ValueError(f"{source.name} has shape {tuple(value.shape)} but {target} requires {tuple(expected[target].shape)}")
            _set_parameter(model, target, value)
            if is_compact:
                parent, _, parameter_name = target.rpartition(".")
                setattr(model.get_submodule(parent), parameter_name + "_kind", kind)
            loaded.add(target)
            completed_bytes += int(source.n_bytes)
            if progress:
                progress(completed_bytes, total_bytes)

    if query_layers != set(range(6, 18)):
        raise ValueError("The GGUF is missing one or more cross-pass message queries.")
    _set_parameter(model, "model.message_input.query", loop_queries)
    missing = set(expected) - loaded
    if missing:
        raise ValueError(f"Model is missing parameters: {sorted(missing)}")
    model.eval()
    return model
