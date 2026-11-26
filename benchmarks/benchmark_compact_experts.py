"""Compare single-token expert kernels with full-size sampled GGUF weights.

Run explicitly using `python -m benchmarks.benchmark_compact_experts`. This
does not load the full language model or measure end-to-end generation.
"""

import numpy as np
import torch
import time
import types
from gguf import GGUFReader, dequantize
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

from inkling_server.compact_experts import decode_compact_experts
from inkling_server.expert_kernels import decode_experts
from inkling_server.experts import install_decode_dispatch
from inkling_server.settings import LoadSettings


def measure(fn, iterations=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def measure_wall(fn, iterations=3):
    fn()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / iterations


def main():
    torch.manual_seed(21)
    hidden, intermediate, experts = 2304, 1152, 8
    reader = GGUFReader(LoadSettings().model_path)
    gate = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_up_exps.weight")
    gate_raw = np.array(gate.data[:experts], copy=True)
    gate_compact = torch.from_numpy(gate_raw).cuda()
    gate_expanded = torch.from_numpy(dequantize(gate_raw, gate.tensor_type)).to("cuda", torch.bfloat16)
    x = torch.randn((1, hidden), device="cuda", dtype=torch.bfloat16)
    indices = torch.arange(experts, device="cuda")
    routing = torch.full((experts,), 1.0 / experts, device="cuda")
    for kind in (6, 8):
        source = next(t for t in reader.tensors if t.name.endswith("ffn_down_exps.weight") and int(t.tensor_type) == kind)
        down_raw = np.array(source.data[:experts], copy=True)
        down_compact = torch.from_numpy(down_raw).cuda()
        down_expanded = torch.from_numpy(dequantize(down_raw, source.tensor_type)).to("cuda", torch.bfloat16)
        expanded = lambda: decode_experts(x, indices, routing, gate_expanded, down_expanded)
        compact = lambda: decode_compact_experts(x, indices, routing, gate_compact, down_compact, intermediate, kind)
        expected, actual = expanded(), compact()
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.005, atol=0.0005)
        max_error = (actual.float() - expected.float()).abs().max().item()
        compact_mib = (gate_compact.nbytes + down_compact.nbytes) / 2**20
        expanded_mib = (gate_expanded.nbytes + down_expanded.nbytes) / 2**20
        expanded_ms, compact_ms = measure(expanded), measure(compact)
        print(f"down_type={kind} experts={experts} expanded={expanded_ms:.3f}ms/{expanded_mib:.1f}MiB "
              f"compact={compact_ms:.3f}ms/{compact_mib:.1f}MiB max_error={max_error:.6g}", flush=True)
        config = Inkling2LoopTextConfig(hidden_size=hidden, moe_intermediate_size=intermediate,
                                        n_routed_experts=experts, num_experts_per_tok=experts)
        with torch.device("meta"):
            expanded_module, compact_module = Inkling2LoopExperts(config), Inkling2LoopExperts(config)
        expanded_module.gate_up_proj = torch.nn.Parameter(gate_expanded, requires_grad=False)
        expanded_module.down_proj = torch.nn.Parameter(down_expanded, requires_grad=False)
        compact_module.gate_up_proj = torch.nn.Parameter(gate_compact, requires_grad=False)
        compact_module.down_proj = torch.nn.Parameter(down_compact, requires_grad=False)
        compact_module.gate_up_proj_kind, compact_module.down_proj_kind = 12, kind
        fake = types.SimpleNamespace(model=types.SimpleNamespace(
            layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(experts=compact_module))]))
        install_decode_dispatch(fake)
        prompt = torch.randn((16, hidden), device="cuda", dtype=torch.bfloat16)
        chosen = indices.repeat(16, 1)
        weights = routing.repeat(16, 1)
        with torch.inference_mode():
            prefill_expanded = lambda: expanded_module(prompt, chosen, weights)
            prefill_compact = lambda: compact_module(prompt, chosen, weights)
            ref, result = prefill_expanded(), prefill_compact()
            torch.testing.assert_close(result.float(), ref.float(), rtol=0.02, atol=0.002)
            print(f"down_type={kind} prefill_tokens=16 expanded={measure_wall(prefill_expanded):.3f}ms "
                  f"compact={measure_wall(prefill_compact):.3f}ms "
                  f"max_error={(result.float() - ref.float()).abs().max().item():.6g}", flush=True)


if __name__ == "__main__":
    main()
