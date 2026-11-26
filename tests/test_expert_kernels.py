import unittest

import torch
import torch.nn.functional as F
import triton

from inkling_server.expert_kernels import _expert_gate_up, decode_experts


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the Triton kernels")
class ExpertKernelTest(unittest.TestCase):
    def test_single_token_expert_activations_and_output(self):
        torch.manual_seed(7)
        hidden, intermediate, experts, selected = 256, 128, 4, 2
        x = torch.randn((1, hidden), device="cuda", dtype=torch.bfloat16)
        gate_up = torch.randn((experts, 2 * intermediate, hidden), device="cuda", dtype=torch.bfloat16) * 0.04
        down = torch.randn((experts, hidden, intermediate), device="cuda", dtype=torch.bfloat16) * 0.04
        indices = torch.tensor([1, 3], device="cuda")
        routing = torch.tensor([0.6, 0.4], device="cuda")
        activation = torch.empty((selected, intermediate), device="cuda", dtype=torch.bfloat16)
        _expert_gate_up[(intermediate, selected)](x, gate_up, indices, activation,
                                                 hidden, intermediate, triton.next_power_of_2(hidden))
        expected = torch.zeros_like(x, dtype=torch.float32)
        for slot in range(selected):
            gate, up = F.linear(x, gate_up[indices[slot]]).chunk(2, dim=-1)
            expected_activation = (4 * torch.tanh(gate.float() / 4) * torch.sigmoid(gate.float()) *
                                   25 * torch.tanh(up.float() / 25)).to(torch.bfloat16)
            torch.testing.assert_close(activation[slot], expected_activation[0], rtol=0, atol=0)
            expected += F.linear(expected_activation, down[indices[slot]]).float() * routing[slot]
        actual = decode_experts(x, indices, routing, gate_up, down)
        torch.testing.assert_close(actual.float(), expected.to(x.dtype).float(), rtol=0.001, atol=0.0001)


if __name__ == "__main__":
    unittest.main()
