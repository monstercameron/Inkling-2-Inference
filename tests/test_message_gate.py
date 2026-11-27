import unittest

import torch
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from inkling_server.message_gate import message_gate


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the Triton kernel")
class MessageGateTest(unittest.TestCase):
    def test_single_token_matches_reference_with_mixed_precision(self):
        torch.manual_seed(84)
        config = Inkling2LoopTextConfig(hidden_size=128, loop_gate_rank=16)
        gate = Inkling2LoopMessageGate(config).cuda().eval()
        with torch.no_grad():
            for parameter in gate.parameters():
                parameter.normal_(0, 0.08)
        for down_dtype in (torch.float32, torch.bfloat16):
            gate.down_proj.to(down_dtype)
            for input_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(down_dtype=down_dtype, input_dtype=input_dtype), torch.inference_mode():
                    hidden = torch.randn(1, 1, 128, device="cuda", dtype=input_dtype)
                    message = torch.randn_like(hidden)
                    expected = gate(hidden, message)
                    actual = message_gate(hidden, message, gate.down_proj.weight,
                                          gate.forget_gate_proj.weight, gate.message_gate_proj.weight)
                    torch.testing.assert_close(actual, expected, rtol=0.0002, atol=0.00002)

    def test_prefill_matches_reference_with_strided_messages(self):
        from inkling_server.message_gate import message_gate_prefill
        torch.manual_seed(99)
        config = Inkling2LoopTextConfig(hidden_size=256, loop_gate_rank=64)
        gate = Inkling2LoopMessageGate(config).cuda().eval()
        with torch.no_grad():
            for parameter in gate.parameters():
                parameter.normal_(0, 0.08)
        gate.down_proj.to(torch.bfloat16)
        with torch.inference_mode():
            hidden = torch.randn(1, 73, 256, device="cuda", dtype=torch.float32)
            # Exercise non-contiguous strided slice as produced by messages.unbind(-2)
            stacked = torch.randn(1, 73, 4, 256, device="cuda", dtype=torch.float32)
            msg = stacked.unbind(-2)[2]
            expected = gate(hidden, msg)
            actual = message_gate_prefill(hidden, msg, gate.down_proj.weight,
                                          gate.forget_gate_proj.weight, gate.message_gate_proj.weight)
            torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3)


if __name__ == "__main__":
    unittest.main()
