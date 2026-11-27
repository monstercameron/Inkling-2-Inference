import inspect
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the fused attention comparison")
class DecisionKernelTest(unittest.TestCase):
    def test_fused_gated_attention_matches_reference(self):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

        reference = inspect.unwrap(torch_chunk_gated_delta_rule)
        for length in (16, 64, 205):
            with self.subTest(length=length):
                torch.manual_seed(4)
                query = torch.randn(1, length, 4, 128, device="cuda", dtype=torch.bfloat16)
                key = torch.randn_like(query)
                value = torch.randn_like(query)
                decay = -torch.rand(1, length, 4, device="cuda")
                beta = torch.rand_like(decay)
                expected, _ = reference(query, key, value, decay, beta, use_qk_l2norm_in_kernel=True)
                actual, _ = chunk_gated_delta_rule(query, key, value, decay, beta, use_qk_l2norm_in_kernel=True)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.001)


if __name__ == "__main__":
    unittest.main()
