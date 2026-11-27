"""Compare chunked and unchunked prefill on a small mixed-precision model.

Run explicitly with `python -m tests.verify_small_prefill`. This diagnostic
uses real checkpoint metadata for parameter types, but random model weights.
It does not establish numerical equivalence for the full checkpoint.
"""

import re

import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from inkling_server.clipping import install_clipping
from inkling_server.convolution import install_short_convolutions
from inkling_server.experts import install_quantized_experts
from inkling_server.message_gate import install_message_gates
from inkling_server.norms import install_fused_norms
from inkling_server.residual import install_attention_residuals
from inkling_server.settings import LoadSettings
from inkling_server.weight_map import map_safetensors_key
from inkling_server.weights import _read_safetensors_header, resolve_checkpoint_files


def layer_pattern(name):
    return re.sub(r"model\.layers\.\d+\.", "model.layers.*.", name)


def build_model():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = Inkling2LoopTextConfig(
        vocab_size=256, unpadded_vocab_size=256, hidden_size=256, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=64,
        sliding_window_size=8, d_rel=16, rel_extent=8, n_layers_per_attn_res_block=2,
        loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3,
        loop_gate_rank=32, moe_intermediate_size=128, n_routed_experts=4,
        num_experts_per_tok=2, layer_types=["hybrid_sliding", "hybrid"] * 3, eos_token_id=1,
    )
    model = Inkling2LoopForCausalLM(config).eval().cuda()
    kinds = {}
    for shard in resolve_checkpoint_files(LoadSettings().model_path):
        with open(shard, "rb", buffering=0) as handle:
            header, _ = _read_safetensors_header(handle)
        for key, meta in header.items():
            mapped = map_safetensors_key(key)
            if mapped and mapped[0] == "text":
                kinds[layer_pattern(mapped[1])] = meta["dtype"]
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            kind = kinds.get(layer_pattern(name))
            if (kind and kind != "F32") or name.endswith("relative_position_bias.proj"):
                parameter.data = parameter.data.bfloat16()
            if parameter.ndim >= 2:
                parameter.normal_(0, 0.04)
            if name.endswith("query"):
                parameter.normal_(0, 0.1)
    return model


def compare(model, tokens, label):
    with torch.inference_mode():
        full = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        for cut in (1, 8, 19):
            first = model(input_ids=tokens[:, :cut], use_cache=True, logits_to_keep=1)
            split = model(input_ids=tokens[:, cut:], cache=first.past_key_values, use_cache=True, logits_to_keep=1)
            a, b = full.logits.float(), split.logits.float()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise AssertionError("Prefill produced non-finite logits")
            delta = (a - b).abs()
            print(f"{label} cut={cut} max={delta.max().item():.6g} mean={delta.mean().item():.6g} "
                  f"top={a.argmax().item()}/{b.argmax().item()}", flush=True)


def main():
    model = build_model()
    tokens = torch.randint(0, 256, (1, 20), device="cuda")
    compare(model, tokens, "reference")
    for install in (install_quantized_experts, install_fused_norms, install_short_convolutions,
                    install_attention_residuals, install_message_gates, install_clipping):
        install(model)
    compare(model, tokens, "optimized")


if __name__ == "__main__":
    main()
