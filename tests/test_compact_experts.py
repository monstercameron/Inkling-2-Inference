import unittest
import types

import numpy as np
import torch
from gguf import GGUFReader, dequantize
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

from inkling_server.compact_experts import decode_compact_experts
from inkling_server.expert_kernels import decode_experts
from inkling_server.experts import install_decode_dispatch
from inkling_server.settings import LoadSettings


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CompactExpertsTest(unittest.TestCase):
    def test_decode_matches_expanded_weights(self):
        reader = GGUFReader(LoadSettings().model_path)
        gate = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_up_exps.weight")
        hidden = 2304
        intermediate = 128
        experts = 2
        gate_raw = np.concatenate((gate.data[:experts, :intermediate],
                                   gate.data[:experts, 1152:1152 + intermediate]), axis=1).copy()
        gate_bf16 = torch.from_numpy(dequantize(gate_raw, gate.tensor_type).copy()).to("cuda", torch.bfloat16)
        gate_gpu = torch.from_numpy(gate_raw).to("cuda")
        torch.manual_seed(21)
        hidden_states = torch.randn((1, hidden), device="cuda", dtype=torch.bfloat16)
        indices = torch.tensor([0, 1], device="cuda")
        weights = torch.tensor([0.6, 0.4], device="cuda")

        for kind in (6, 8):
            with self.subTest(kind=kind):
                source = next(t for t in reader.tensors if t.name.endswith("ffn_down_exps.weight") and int(t.tensor_type) == kind)
                encoded_size = 22 if kind == 6 else 34
                raw = source.data[:experts, :, :encoded_size * (intermediate // 32)].copy()
                expanded = torch.from_numpy(dequantize(raw, source.tensor_type).copy()).to("cuda", torch.bfloat16)
                compact = torch.from_numpy(raw).to("cuda")
                expected = decode_experts(hidden_states, indices, weights, gate_bf16, expanded)
                actual = decode_compact_experts(hidden_states, indices, weights, gate_gpu, compact, intermediate, kind)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.005, atol=0.0005)

                config = Inkling2LoopTextConfig(hidden_size=hidden, moe_intermediate_size=intermediate,
                                                n_routed_experts=experts, num_experts_per_tok=2)
                with torch.device("meta"):
                    reference = Inkling2LoopExperts(config)
                    test_module = Inkling2LoopExperts(config)
                reference.gate_up_proj = torch.nn.Parameter(gate_bf16, requires_grad=False)
                reference.down_proj = torch.nn.Parameter(expanded, requires_grad=False)
                test_module.gate_up_proj = torch.nn.Parameter(gate_gpu, requires_grad=False)
                test_module.down_proj = torch.nn.Parameter(compact, requires_grad=False)
                test_module.gate_up_proj_kind = 12
                test_module.down_proj_kind = kind
                fake_model = types.SimpleNamespace(model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(experts=test_module))]))
                install_decode_dispatch(fake_model)
                inputs = torch.randn((3, hidden), device="cuda", dtype=torch.bfloat16)
                chosen = torch.tensor([[0, 1], [1, 0], [0, 1]], device="cuda")
                routing = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]], device="cuda")
                expected_prefill = reference(inputs, chosen, routing)
                actual_prefill = test_module(inputs, chosen, routing)
                torch.testing.assert_close(actual_prefill.float(), expected_prefill.float(), rtol=0.02, atol=0.002)


if __name__ == "__main__":
    unittest.main()
