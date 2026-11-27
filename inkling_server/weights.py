"""Streamed bounded-buffer loader for official Inkling 2 Mini NVFP4/MXFP8 safetensors."""

import json
import struct
from pathlib import Path

import torch
from transformers import Inkling2LoopConfig, Inkling2LoopForCausalLM
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel, Inkling2VisionRotaryEmbedding

from .errors import ModelLoadCancelled
from .quantization import read_file_gpu, swizzle_block_scales_32_4_4
from .weight_map import map_safetensors_key


SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
}


def resolve_checkpoint_files(path: str | Path) -> list[Path]:
    """Resolve a checkpoint directory, index file, or single safetensors file to shard paths."""
    target = Path(path)
    if target.is_file():
        if target.suffix == ".safetensors":
            return [target]
        if target.name.endswith(".index.json"):
            index = json.loads(target.read_text(encoding="utf-8"))
            shards = sorted(set(index["weight_map"].values()))
            return [target.parent / shard for shard in shards]
        raise ValueError(f"Unsupported checkpoint file: {target}. Select a safetensors checkpoint directory or file.")
    if target.is_dir():
        index_file = target / "model.safetensors.index.json"
        if index_file.is_file():
            index = json.loads(index_file.read_text(encoding="utf-8"))
            shards = sorted(set(index["weight_map"].values()))
            return [target / shard for shard in shards]
        single = target / "model.safetensors"
        if single.is_file():
            return [single]
        shards = sorted(p for p in target.glob("model-*.safetensors") if p.is_file())
        if shards:
            return shards
        raise FileNotFoundError(f"No model safetensors files found in {target}")
    raise FileNotFoundError(f"Checkpoint path not found: {target}")


def _read_safetensors_header(file) -> tuple[dict, int]:
    file.seek(0)
    raw_len = file.read(8)
    if len(raw_len) != 8:
        raise EOFError("Incomplete safetensors header length.")
    header_len = struct.unpack("<Q", raw_len)[0]
    raw_header = file.read(header_len)
    if len(raw_header) != header_len:
        raise EOFError("Incomplete safetensors header.")
    header = json.loads(raw_header.decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + header_len


def _set_parameter(model, name, tensor):
    parent, _, parameter_name = name.rpartition(".")
    module = model.get_submodule(parent)
    setattr(module, parameter_name, torch.nn.Parameter(tensor, requires_grad=False))


def _deinterleave_dim1(tensor: torch.Tensor) -> torch.Tensor:
    """Apply HF Interleave(dim=1): convert [gate_0, up_0, gate_1, up_1, ...] rows to [gate..., up...]."""
    shape = list(tensor.shape)
    shape[1:2] = [shape[1] // 2, 2]
    return tensor.reshape(shape).transpose(1, 2).reshape(tensor.shape).contiguous()


def _install_layer_experts(layer_module, entries: dict[str, torch.Tensor]):
    """Attach native NVFP4 or MXFP8 weights and pre-swizzled block scales to an expert module."""
    experts = layer_module.mlp.experts
    w13 = entries["w13_weight"]
    w13_scale = entries["w13_weight_scale"]
    w2 = entries["w2_weight"]
    w2_scale = entries["w2_weight_scale"]

    # De-interleave w13 rows once at load time so scaled_mm outputs [gate, up] directly.
    w13 = _deinterleave_dim1(w13)
    w13_scale = _deinterleave_dim1(w13_scale)

    # Free placeholder meta parameters so only quantized weights live on the module.
    if hasattr(experts, "gate_up_proj"):
        del experts.gate_up_proj
    if hasattr(experts, "down_proj"):
        del experts.down_proj

    if "w13_weight_amax" in entries:
        experts.quant_format = "nvfp4"
        experts.register_buffer("w13_weight", w13.view(torch.float4_e2m1fn_x2), persistent=False)
        experts.register_buffer("w13_scale", swizzle_block_scales_32_4_4(w13_scale), persistent=False)
        w13_factor = (entries["w13_weight_amax"].float() / entries["w13_weight_outer_scale_denominator"].float()).contiguous()
        experts.register_buffer("w13_factor", w13_factor, persistent=False)

        experts.register_buffer("w2_weight", w2.view(torch.float4_e2m1fn_x2), persistent=False)
        experts.register_buffer("w2_scale", swizzle_block_scales_32_4_4(w2_scale), persistent=False)
        w2_factor = (entries["w2_weight_amax"].float() / entries["w2_weight_outer_scale_denominator"].float()).contiguous()
        experts.register_buffer("w2_factor", w2_factor, persistent=False)
    else:
        experts.quant_format = "mxfp8"
        experts.register_buffer("w13_weight", w13.contiguous(), persistent=False)
        experts.register_buffer("w13_scale", swizzle_block_scales_32_4_4(w13_scale.view(torch.float8_e8m0fnu)), persistent=False)

        experts.register_buffer("w2_weight", w2.contiguous(), persistent=False)
        experts.register_buffer("w2_scale", swizzle_block_scales_32_4_4(w2_scale.view(torch.float8_e8m0fnu)), persistent=False)


def load_checkpoint(path: str | Path, assets: Path, *, progress=None, cancel=None):
    """Stream official NVFP4/MXFP8 safetensors into GPU-resident text and vision models."""
    shards = resolve_checkpoint_files(path)
    config_source = Path(path) if (Path(path).is_dir() and (Path(path) / "config.json").is_file()) else assets
    full_config = Inkling2LoopConfig.from_pretrained(config_source, local_files_only=True)
    text_config = full_config.text_config
    vision_config = full_config.vision_config

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            text_model = Inkling2LoopForCausalLM(text_config)
            vision_model = Inkling2VisionModel(vision_config)
    finally:
        torch.set_default_dtype(prev_dtype)

    expected_text = text_model.state_dict()
    expected_vision = vision_model.state_dict()
    loaded_text = set()
    loaded_vision = set()
    message_queries = {}
    layer_experts: dict[int, dict[str, torch.Tensor]] = {}

    shard_headers = []
    total_bytes = 0
    for shard in shards:
        with open(shard, "rb", buffering=0) as file:
            header, data_base = _read_safetensors_header(file)
        shard_headers.append((shard, header, data_base))
        total_bytes += sum(entry["data_offsets"][1] - entry["data_offsets"][0] for entry in header.values())

    completed_bytes = 0
    if progress:
        progress(0, total_bytes)

    for shard, header, data_base in shard_headers:
        with open(shard, "rb", buffering=0) as file:
            for name, meta in header.items():
                if cancel is not None and cancel.is_set():
                    text_model = vision_model = None
                    layer_experts.clear()
                    message_queries.clear()
                    raise ModelLoadCancelled("Model loading was cancelled.")
                mapped = map_safetensors_key(name)
                if mapped is None:
                    raise ValueError(f"Unrecognized safetensors key: {name}")
                group, target = mapped
                dtype_name = meta["dtype"]
                if dtype_name not in SAFETENSORS_DTYPES:
                    raise ValueError(f"Unsupported safetensors dtype {dtype_name} for {name}")
                dtype = SAFETENSORS_DTYPES[dtype_name]
                shape = tuple(int(dim) for dim in meta["shape"])
                start_off, end_off = meta["data_offsets"]
                n_bytes = end_off - start_off

                try:
                    raw = read_file_gpu(
                        file, data_base + start_off, n_bytes, cancel=cancel,
                        progress=(lambda current: progress(completed_bytes + current, total_bytes)) if progress else None,
                    )
                except ModelLoadCancelled:
                    text_model = vision_model = None
                    layer_experts.clear()
                    message_queries.clear()
                    raise

                tensor = raw.view(dtype).reshape(shape)
                del raw

                if group == "text":
                    if target not in expected_text:
                        raise ValueError(f"Unexpected text parameter {target} from {name}")
                    if target == "lm_head.weight":
                        tensor = tensor[:text_config.unpadded_vocab_size].contiguous()
                    if tuple(tensor.shape) != tuple(expected_text[target].shape):
                        raise ValueError(f"{name} has shape {tuple(tensor.shape)} but {target} requires {tuple(expected_text[target].shape)}")
                    expected_dtype = expected_text[target].dtype
                    if tensor.dtype != expected_dtype:
                        tensor = tensor.to(expected_dtype)
                    _set_parameter(text_model, target, tensor)
                    loaded_text.add(target)
                elif group == "vision":
                    if target not in expected_vision:
                        raise ValueError(f"Unexpected vision parameter {target} from {name}")
                    if tuple(tensor.shape) != tuple(expected_vision[target].shape):
                        raise ValueError(f"{name} has shape {tuple(tensor.shape)} but {target} requires {tuple(expected_vision[target].shape)}")
                    expected_dtype = expected_vision[target].dtype
                    if tensor.dtype != expected_dtype:
                        tensor = tensor.to(expected_dtype)
                    _set_parameter(vision_model, target, tensor)
                    loaded_vision.add(target)
                elif group == "message_query":
                    message_queries[target] = tensor
                elif group == "expert":
                    layer_str, field = target.split(".", 1)
                    layer_idx = int(layer_str)
                    bucket = layer_experts.setdefault(layer_idx, {})
                    bucket[field] = tensor
                    # Finalize each layer as soon as all its expert tensors arrive to keep peak memory flat.
                    required_nvfp4 = {
                        "w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
                        "w2_weight", "w2_weight_scale", "w2_weight_amax", "w2_weight_outer_scale_denominator",
                    }
                    required_mxfp8 = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
                    is_nvfp4 = "w13_weight_amax" in bucket or "w2_weight_amax" in bucket or (
                        "w13_weight" in bucket and bucket["w13_weight"].dtype == torch.uint8
                    )
                    if is_nvfp4 and required_nvfp4.issubset(bucket):
                        _install_layer_experts(text_model.model.layers[layer_idx], bucket)
                        layer_experts.pop(layer_idx)
                        loaded_text.add(f"model.layers.{layer_idx}.mlp.experts.gate_up_proj")
                        loaded_text.add(f"model.layers.{layer_idx}.mlp.experts.down_proj")
                    elif not is_nvfp4 and required_mxfp8.issubset(bucket):
                        _install_layer_experts(text_model.model.layers[layer_idx], bucket)
                        layer_experts.pop(layer_idx)
                        loaded_text.add(f"model.layers.{layer_idx}.mlp.experts.gate_up_proj")
                        loaded_text.add(f"model.layers.{layer_idx}.mlp.experts.down_proj")

                completed_bytes += n_bytes
                if progress:
                    progress(completed_bytes, total_bytes)

    if layer_experts:
        raise ValueError(f"Incomplete quantized expert tensors for layers: {sorted(layer_experts)}")

    # Merge middle-cycle cross-pass message queries into [num_loop_layers, 4, hidden_size].
    q_key = "model.llm.middle_cycle_cross_pass_queries"
    kv_key = "model.llm.middle_cycle_cross_pass_kv_queries"
    if q_key not in message_queries or kv_key not in message_queries:
        raise ValueError("Checkpoint is missing cross-pass message queries.")
    queries = message_queries[q_key].unflatten(0, (-1, 2))
    kv_queries = message_queries[kv_key].unflatten(0, (-1, 2))
    merged = torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1).contiguous()
    if tuple(merged.shape) != tuple(expected_text["model.message_input.query"].shape):
        raise ValueError(f"Merged message queries shape {tuple(merged.shape)} does not match {tuple(expected_text['model.message_input.query'].shape)}")
    _set_parameter(text_model, "model.message_input.query", merged)
    loaded_text.add("model.message_input.query")

    missing_text = set(expected_text) - loaded_text
    if missing_text:
        raise ValueError(f"Text model is missing parameters: {sorted(missing_text)}")
    missing_vision = set(expected_vision) - loaded_vision
    if missing_vision:
        raise ValueError(f"Vision model is missing parameters: {sorted(missing_vision)}")

    # Rotary frequencies are non-persistent buffers and must be materialized after meta initialization.
    vision_model.rotary_emb = Inkling2VisionRotaryEmbedding(vision_config).to("cuda")
    text_model.eval()
    vision_model.eval()
    return text_model, vision_model
