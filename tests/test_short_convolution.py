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

    def test_prefill_static_and_dynamic_conv_match_reference_across_chunks(self):
        from transformers import Inkling2LoopTextConfig
        from transformers.cache_utils import DynamicCache
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopDynamicShortConvolution,
            Inkling2LoopShortConvolution,
        )
        from inkling_server.convolution import install_short_convolutions

        torch.manual_seed(2026)
        cfg = Inkling2LoopTextConfig(
            hidden_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=64, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=64,
            sconv_kernel_size=4, layer_types=["hybrid_sliding", "hybrid"],
        )

        # Static ShortConvolution across 2 prefill chunks + 1 decode step
        ref_s = Inkling2LoopShortConvolution(128, 4, layer_idx=0, conv_idx=0).cuda().float().eval()
        opt_s = Inkling2LoopShortConvolution(128, 4, layer_idx=0, conv_idx=0).cuda().float().eval()
        opt_s.load_state_dict(ref_s.state_dict())
        install_short_convolutions(opt_s)

        c_ref, c_opt = DynamicCache(config=cfg), DynamicCache(config=cfg)
        x1 = torch.randn(1, 37, 128, device="cuda", dtype=torch.bfloat16)
        x2 = torch.randn(1, 19, 128, device="cuda", dtype=torch.bfloat16)
        x3 = torch.randn(1, 1, 128, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            for chunk in (x1, x2, x3):
                torch.testing.assert_close(
                    opt_s(chunk, cache=c_opt).float(),
                    ref_s(chunk, cache=c_ref).float(),
                    rtol=1e-3, atol=1e-3,
                )

        # DynamicShortConvolution across 2 prefill chunks + 1 decode step
        ref_d = Inkling2LoopDynamicShortConvolution(128, 256, 2, 4, layer_idx=1, conv_idx=0).cuda().bfloat16().eval()
        opt_d = Inkling2LoopDynamicShortConvolution(128, 256, 2, 4, layer_idx=1, conv_idx=0).cuda().bfloat16().eval()
        with torch.no_grad():
            ref_d.static_weight.normal_(0, 0.1)
            ref_d.weight_proj.weight.normal_(0, 0.05)
        opt_d.load_state_dict(ref_d.state_dict())
        install_short_convolutions(opt_d)

        c_ref, c_opt = DynamicCache(config=cfg), DynamicCache(config=cfg)
        for length in (37, 19, 1):
            x = torch.randn(1, length, 128, device="cuda", dtype=torch.bfloat16)
            dyn = torch.randn(1, length, 256, device="cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                torch.testing.assert_close(
                    opt_d(x, dyn, cache=c_opt).float(),
                    ref_d(x, dyn, cache=c_ref).float(),
                    rtol=5e-3, atol=5e-3,
                )


if __name__ == "__main__":
    unittest.main()
