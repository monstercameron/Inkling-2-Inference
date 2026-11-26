import math
import unittest

import torch
import torch.nn.functional as F

from inkling_server.convolution import short_conv


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the Triton kernel")
class ShortConvolutionTest(unittest.TestCase):
    def test_decode_matches_pytorch_and_preserves_full_precision_cache(self):
        torch.manual_seed(132)
        for input_dtype in (torch.float32, torch.bfloat16):
            for weight_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(input_dtype=input_dtype, weight_dtype=weight_dtype):
                    x = torch.randn(2, 1, 64, device="cuda", dtype=input_dtype)
                    state = torch.randn(2, 64, 4, device="cuda", dtype=torch.float32)
                    weights = torch.randn(64, 1, 4, device="cuda", dtype=weight_dtype)
                    history = torch.cat((state, x.float().transpose(1, 2)), dim=-1)
                    conv = F.conv1d(history.to(weight_dtype), weights, groups=64)[..., -1:]
                    expected = ((conv.float().transpose(1, 2) + x.float()) / math.sqrt(5)).to(input_dtype)
                    actual = short_conv(x, state, weights)
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.004, atol=0.002)
                    torch.testing.assert_close(state, history[:, :, -4:], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
