"""Check compact addressing across real, full-size GGUF expert tensors.

Run explicitly with `python -m tests.verify_compact_layer`. It loads one
layer's compact expert tensors and expands only eight selected experts. This
is not a full-model test. Loading stops between chunks below 10 GiB of
available Windows physical memory.
"""

import gc
import threading
import types

import numpy as np
import torch
from gguf import GGUFReader, dequantize
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts, Inkling2LoopTopKRouter

from inkling_server.compact_experts import decode_compact_experts
from inkling_server.expert_kernels import decode_experts
from inkling_server.experts import install_decode_dispatch
from inkling_server.settings import LoadSettings
from inkling_server.system_memory import system_memory
from inkling_server.weights import _read_compact_expert


def main():
    min_free_gib = 10.0
    memory = system_memory()
    if memory is None or memory["physical_available_gib"] < min_free_gib:
        raise RuntimeError("Windows memory headroom is unavailable or below 10 GiB")
    path = LoadSettings().model_path
    reader = GGUFReader(path)
    gate = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_up_exps.weight")
    chosen = np.array([0, 17, 31, 63, 79, 95, 111, 127])
    actual_indices = torch.as_tensor(chosen, device="cuda")
    local_indices = torch.arange(len(chosen), device="cuda")
    routing = torch.full((len(chosen),), 1 / len(chosen), device="cuda")
    cancelled = threading.Event()
    lowest = memory["physical_available_gib"]

    def monitor(_):
        nonlocal lowest
        current = system_memory()
        if current is None:
            cancelled.set()
        else:
            lowest = min(lowest, current["physical_available_gib"])
            if current["physical_available_gib"] < min_free_gib:
                cancelled.set()

    def load_raw(file, source):
        shape = tuple(int(value) for value in reversed(source.shape))
        return _read_compact_expert(file, source, shape, cancel=cancelled, progress=monitor)

    def selected_expanded(source, indices=chosen):
        data = np.array(source.data[indices], copy=True)
        return torch.from_numpy(dequantize(data, source.tensor_type)).to("cuda", torch.bfloat16)

    gate_compact = gate_expanded = down_compact = down_expanded = None
    compact_module = expanded_module = wrapper = None
    dynamic_gate = dynamic_down = dynamic_module = None
    try:
        with torch.inference_mode(), open(path, "rb", buffering=0) as file:
            gate_compact = load_raw(file, gate)
            gate_expanded = selected_expanded(gate)
            monitor(0)
            if cancelled.is_set():
                raise RuntimeError("Stopped after Windows memory fell below 10 GiB")
            for kind in (6, 8):
                down = next(t for t in reader.tensors if t.name.endswith("ffn_down_exps.weight") and int(t.tensor_type) == kind)
                down_compact = load_raw(file, down)
                down_expanded = selected_expanded(down)
                monitor(0)
                if cancelled.is_set():
                    raise RuntimeError("Stopped after Windows memory fell below 10 GiB")
                maximum = 0.0
                for seed in range(3):
                    torch.manual_seed(seed)
                    hidden = torch.randn((1, 2304), device="cuda", dtype=torch.bfloat16)
                    expected = decode_experts(hidden, local_indices, routing, gate_expanded, down_expanded)
                    actual = decode_compact_experts(hidden, actual_indices, routing, gate_compact, down_compact, 1152, kind)
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.005, atol=0.0005)
                    maximum = max(maximum, (actual.float() - expected.float()).abs().max().item())
                print(f"down_type={kind} expert_indices={chosen.tolist()} max_error={maximum:.6g}", flush=True)
                compact_config = Inkling2LoopTextConfig(hidden_size=2304, moe_intermediate_size=1152,
                                                        n_routed_experts=128, num_experts_per_tok=8)
                expanded_config = Inkling2LoopTextConfig(hidden_size=2304, moe_intermediate_size=1152,
                                                         n_routed_experts=8, num_experts_per_tok=8)
                with torch.device("meta"):
                    compact_module = Inkling2LoopExperts(compact_config)
                    expanded_module = Inkling2LoopExperts(expanded_config)
                compact_module.gate_up_proj = torch.nn.Parameter(gate_compact.reshape(gate.data.shape), requires_grad=False)
                compact_module.down_proj = torch.nn.Parameter(down_compact.reshape(down.data.shape), requires_grad=False)
                compact_module.gate_up_proj_kind, compact_module.down_proj_kind = 12, kind
                expanded_module.gate_up_proj = torch.nn.Parameter(gate_expanded, requires_grad=False)
                expanded_module.down_proj = torch.nn.Parameter(down_expanded, requires_grad=False)
                wrapper = types.SimpleNamespace(model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(experts=compact_module))]))
                install_decode_dispatch(wrapper)
                prompt = torch.randn((16, 2304), device="cuda", dtype=torch.bfloat16)
                actual_choices = actual_indices.repeat(16, 1)
                local_choices = local_indices.repeat(16, 1)
                weights = routing.repeat(16, 1)
                expected = expanded_module(prompt, local_choices, weights)
                actual = compact_module(prompt, actual_choices, weights)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.002)
                print(f"down_type={kind} prefill_tokens=16 max_error={(actual.float() - expected.float()).abs().max().item():.6g}", flush=True)

                router = Inkling2LoopTopKRouter(compact_config).cuda()
                gate_source = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_inp.weight")
                bias_source = next(t for t in reader.tensors if t.name == "blk.0.exp_probs_b.bias")
                router.weight = torch.nn.Parameter(torch.from_numpy(gate_source.data.copy()).cuda(), requires_grad=False)
                router.e_score_correction_bias = torch.from_numpy(bias_source.data.copy()).cuda()
                torch.manual_seed(100 + kind)
                routed_input = torch.randn((2, 2304), device="cuda", dtype=torch.bfloat16)
                _, routed_weights, routed_ids = router(routed_input)
                unique_ids = torch.unique(routed_ids, sorted=True)
                unique_cpu = unique_ids.cpu().numpy()
                monitor(0)
                if cancelled.is_set():
                    raise RuntimeError("Stopped after Windows memory fell below 10 GiB")
                dynamic_gate = selected_expanded(gate, unique_cpu)
                dynamic_down = selected_expanded(down, unique_cpu)
                monitor(0)
                if cancelled.is_set():
                    raise RuntimeError("Stopped after Windows memory fell below 10 GiB")
                dynamic_config = Inkling2LoopTextConfig(hidden_size=2304, moe_intermediate_size=1152,
                                                        n_routed_experts=len(unique_cpu), num_experts_per_tok=8)
                with torch.device("meta"):
                    dynamic_module = Inkling2LoopExperts(dynamic_config)
                dynamic_module.gate_up_proj = torch.nn.Parameter(dynamic_gate, requires_grad=False)
                dynamic_module.down_proj = torch.nn.Parameter(dynamic_down, requires_grad=False)
                local_routed_ids = torch.searchsorted(unique_ids, routed_ids)
                expected = dynamic_module(routed_input, local_routed_ids, routed_weights)
                actual = compact_module(routed_input, routed_ids, routed_weights)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.002)
                print(f"down_type={kind} routed_tokens=2 unique_experts={len(unique_cpu)} "
                      f"max_error={(actual.float() - expected.float()).abs().max().item():.6g}", flush=True)
                dynamic_gate = dynamic_down = dynamic_module = None
                compact_module = expanded_module = wrapper = None
                down_compact = down_expanded = None
                gc.collect()
                torch.cuda.empty_cache()
            print(f"Lowest Windows available: {lowest:.2f} GiB", flush=True)
    finally:
        gate_compact = gate_expanded = down_compact = down_expanded = None
        compact_module = expanded_module = wrapper = None
        dynamic_gate = dynamic_down = dynamic_module = None
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
