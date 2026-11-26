"""Load and run the model's local GGUF vision encoder."""

import torch
from gguf import GGUFReader
from transformers import Inkling2LoopConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel, Inkling2VisionRotaryEmbedding

from .weights import _set_parameter
from .errors import ModelLoadCancelled
from .quantization import read_file_gpu


VISION_NAMES = {
    "v.class_embd": "embeddings.class_embedding",
    "v.class_position_embd.weight": "embeddings.cls_position_embedding",
    "v.patch_embd.weight": "embeddings.patch_embedding.weight",
    "v.position_embd.weight": "embeddings.position_embedding.weight",
    "v.pre_ln.weight": "pre_layernorm.weight",
    "v.pre_ln.bias": "pre_layernorm.bias",
    "mm.1.weight": "merger.linear_1.weight",
    "mm.2.weight": "merger.linear_2.weight",
}
BLOCK_NAMES = {
    "ln1": "layernorm_before", "ln2": "layernorm_after",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_out": "self_attn.out_proj",
    "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2",
}


def vision_name(name):
    if name in VISION_NAMES:
        return VISION_NAMES[name]
    if not name.startswith("v.blk."):
        return None
    _, _, layer, module, suffix = name.split(".", 4)
    if module in ("ls1", "ls2"):
        return f"layers.{layer}.lambda_{module[-1]}"
    if module in BLOCK_NAMES:
        return f"layers.{layer}.{BLOCK_NAMES[module]}.{suffix}"
    return None


def load_vision_model(path, assets, cancel=None, progress=None):
    reader = GGUFReader(path)
    config = Inkling2LoopConfig.from_pretrained(assets, local_files_only=True).vision_config
    with torch.device("meta"):
        model = Inkling2VisionModel(config)
    expected = model.state_dict()
    loaded = set()
    total_bytes = sum(int(source.n_bytes) for source in reader.tensors)
    completed_bytes = 0
    if progress:
        progress(0, total_bytes)
    with open(path, "rb", buffering=0) as file:
        for source in reader.tensors:
            if cancel is not None and cancel.is_set():
                model = None
                if "data" in locals():
                    data = None
                raise ModelLoadCancelled("Model loading was cancelled.")
            target = vision_name(source.name)
            if target not in expected:
                raise ValueError(f"No vision parameter matches {source.name}")
            shape = tuple(int(n) for n in reversed(source.shape))
            kind = int(source.tensor_type)
            if kind not in (0, 30):
                raise ValueError(f"Unsupported vision tensor format {source.tensor_type}")
            try:
                data = read_file_gpu(file, source.data_offset, source.n_bytes, cancel=cancel,
                                     progress=(lambda current: progress(completed_bytes + current, total_bytes)) if progress else None)
            except ModelLoadCancelled:
                model = None
                data = None
                raise
            if kind == 30:
                data = data.view(torch.bfloat16).reshape(shape)
            else:
                data = data.view(torch.float32).reshape(shape).to(torch.bfloat16)
            if source.name == "v.patch_embd.weight":
                data = data.permute(0, 2, 3, 1).contiguous().reshape(expected[target].shape)
            if tuple(data.shape) != tuple(expected[target].shape):
                raise ValueError(f"Vision tensor {source.name} shape {tuple(data.shape)} does not match {target} {tuple(expected[target].shape)}")
            _set_parameter(model, target, data)
            loaded.add(target)
            completed_bytes += int(source.n_bytes)
            if progress:
                progress(completed_bytes, total_bytes)
    missing = set(expected) - loaded
    if missing:
        raise ValueError(f"Vision model is missing parameters: {sorted(missing)}")
    # Rotary frequencies are non-persistent buffers and must be materialized after meta initialization.
    model.rotary_emb = Inkling2VisionRotaryEmbedding(config).to("cuda")
    model.eval()
    return model
