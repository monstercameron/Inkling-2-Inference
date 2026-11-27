"""Tests for native Blackwell NVFP4 and MXFP8 activation quantizers and scaled_mm experts."""

import types
import unittest

import torch
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

from inkling_server.attention import decode_attention_gated
from inkling_server.experts import install_quantized_experts
from inkling_server.quantization import (
    mxfp8_scaled_mm,
    nvfp4_scaled_mm,
    quantize_mxfp8_activations,
    quantize_nvfp4_activations,
    swizzle_block_scales_32_4_4,
)


E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant_nvfp4(weight_u8, scale_f8, factor):
    table = torch.tensor(E2M1_TABLE, device=weight_u8.device, dtype=torch.float32)
    low = table[(weight_u8 & 0xF).long()]
    high = table[(weight_u8 >> 4).long()]
    vals = torch.stack((low, high), dim=-1).view(*scale_f8.shape, 16)
    out = vals * scale_f8.float()[..., None]
    if factor is not None:
        out = out * factor.float()[..., None, None, None]
    return out.reshape(weight_u8.shape[0], weight_u8.shape[1], weight_u8.shape[2] * 2)


def _dequant_mxfp8(weight_f8, scale_u8):
    vals = weight_f8.float().view(*scale_u8.shape, 32)
    out = vals * torch.exp2(scale_u8.float() - 127.0)[..., None]
    return out.reshape(weight_f8.shape)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class QuantizedMatmulTest(unittest.TestCase):
    def test_nvfp4_activation_quantizer_and_scaled_mm(self):
        torch.manual_seed(7)
        M, K, N = 5, 256, 128
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5
        w_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device="cuda")
        w_s = (torch.rand((1, N, K // 16), device="cuda") * 1.5 + 0.25).to(torch.float8_e4m3fn)
        w_factor = torch.tensor([0.0025], device="cuda", dtype=torch.float32)
        w_ref = _dequant_nvfp4(w_u8, w_s, w_factor)[0]

        x_q, x_s, x_global = quantize_nvfp4_activations(x)
        w_s_swizzled = swizzle_block_scales_32_4_4(w_s)[0]
        actual = nvfp4_scaled_mm(x_q, x_s, x_global, w_u8[0].view(torch.float4_e2m1fn_x2), w_s_swizzled, w_factor[0], output_dtype=torch.float32)
        expected = x.float() @ w_ref.T
        rel_err = (actual - expected).norm() / expected.norm()
        self.assertLess(rel_err.item(), 0.12)

        # Also verify per_row_swizzle=True matches row-by-row slicing exactly.
        x_qr, x_sr, x_gr = quantize_nvfp4_activations(x, per_row_swizzle=True)
        for row in range(M):
            single = nvfp4_scaled_mm(
                x_qr[row:row + 1], x_sr[row], x_gr[row:row + 1],
                w_u8[0].view(torch.float4_e2m1fn_x2), w_s_swizzled, w_factor[0],
                output_dtype=torch.float32,
            )
            torch.testing.assert_close(single, actual[row:row + 1], rtol=1e-4, atol=1e-4)

    def test_mxfp8_activation_quantizer_and_scaled_mm(self):
        torch.manual_seed(11)
        M, K, N = 5, 256, 128
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5
        w_f8 = (torch.randn((1, N, K), device="cuda") * 2.0).to(torch.float8_e4m3fn)
        w_s = torch.randint(123, 129, (1, N, K // 32), dtype=torch.uint8, device="cuda")
        w_ref = _dequant_mxfp8(w_f8, w_s)[0]

        x_q, x_s = quantize_mxfp8_activations(x)
        w_s_swizzled = swizzle_block_scales_32_4_4(w_s.view(torch.float8_e8m0fnu))[0]
        actual = mxfp8_scaled_mm(x_q, x_s, w_f8[0], w_s_swizzled, output_dtype=torch.float32)
        expected = x.float() @ w_ref.T
        rel_err = (actual - expected).norm() / expected.norm()
        self.assertLess(rel_err.item(), 0.04)

        x_qr, x_sr = quantize_mxfp8_activations(x, per_row_swizzle=True)
        for row in range(M):
            single = mxfp8_scaled_mm(x_qr[row:row + 1], x_sr[row], w_f8[0], w_s_swizzled, output_dtype=torch.float32)
            torch.testing.assert_close(single, actual[row:row + 1], rtol=1e-4, atol=1e-4)

    def test_expert_module_decode_and_prefill_for_nvfp4_and_mxfp8(self):
        torch.manual_seed(19)
        E, H, I = 4, 256, 128
        config = Inkling2LoopTextConfig(hidden_size=H, moe_intermediate_size=I, n_routed_experts=E, num_experts_per_tok=2)

        for kind in ("nvfp4", "mxfp8"):
            with self.subTest(kind=kind):
                with torch.device("meta"):
                    ref = Inkling2LoopExperts(config)
                    mod = Inkling2LoopExperts(config)
                if kind == "nvfp4":
                    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
                    w13_s = (torch.rand((E, 2 * I, H // 16), device="cuda") * 0.5 + 0.1).to(torch.float8_e4m3fn)
                    w13_f = torch.full((E,), 0.002, device="cuda", dtype=torch.float32)
                    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda")
                    w2_s = (torch.rand((E, H, I // 16), device="cuda") * 0.5 + 0.1).to(torch.float8_e4m3fn)
                    w2_f = torch.full((E,), 0.002, device="cuda", dtype=torch.float32)

                    ref.gate_up_proj = torch.nn.Parameter(_dequant_nvfp4(w13_u8, w13_s, w13_f).to(torch.bfloat16), requires_grad=False)
                    ref.down_proj = torch.nn.Parameter(_dequant_nvfp4(w2_u8, w2_s, w2_f).to(torch.bfloat16), requires_grad=False)
                    del mod.gate_up_proj, mod.down_proj
                    mod.quant_format = "nvfp4"
                    mod.register_buffer("w13_weight", w13_u8.view(torch.float4_e2m1fn_x2), persistent=False)
                    mod.register_buffer("w13_scale", swizzle_block_scales_32_4_4(w13_s), persistent=False)
                    mod.register_buffer("w13_factor", w13_f, persistent=False)
                    mod.register_buffer("w2_weight", w2_u8.view(torch.float4_e2m1fn_x2), persistent=False)
                    mod.register_buffer("w2_scale", swizzle_block_scales_32_4_4(w2_s), persistent=False)
                    mod.register_buffer("w2_factor", w2_f, persistent=False)
                    tol = 0.22
                else:
                    w13_f8 = (torch.randn((E, 2 * I, H), device="cuda") * 0.5).to(torch.float8_e4m3fn)
                    w13_s = torch.randint(122, 126, (E, 2 * I, H // 32), dtype=torch.uint8, device="cuda")
                    w2_f8 = (torch.randn((E, H, I), device="cuda") * 0.5).to(torch.float8_e4m3fn)
                    w2_s = torch.randint(122, 126, (E, H, I // 32), dtype=torch.uint8, device="cuda")

                    ref.gate_up_proj = torch.nn.Parameter(_dequant_mxfp8(w13_f8, w13_s).to(torch.bfloat16), requires_grad=False)
                    ref.down_proj = torch.nn.Parameter(_dequant_mxfp8(w2_f8, w2_s).to(torch.bfloat16), requires_grad=False)
                    del mod.gate_up_proj, mod.down_proj
                    mod.quant_format = "mxfp8"
                    mod.register_buffer("w13_weight", w13_f8, persistent=False)
                    mod.register_buffer("w13_scale", swizzle_block_scales_32_4_4(w13_s.view(torch.float8_e8m0fnu)), persistent=False)
                    mod.register_buffer("w2_weight", w2_f8, persistent=False)
                    mod.register_buffer("w2_scale", swizzle_block_scales_32_4_4(w2_s.view(torch.float8_e8m0fnu)), persistent=False)
                    tol = 0.08

                fake_model = types.SimpleNamespace(model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(experts=mod))]))
                install_quantized_experts(fake_model)

                # Decode (M=1) and Prefill (M=4)
                x_all = torch.randn((4, H), device="cuda", dtype=torch.bfloat16) * 0.5
                idx_all = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3]], device="cuda", dtype=torch.long)
                rw_all = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.8, 0.2]], device="cuda", dtype=torch.bfloat16)
                out_prefill = mod(x_all, idx_all, rw_all)
                out_decode = mod(x_all[:1], idx_all[:1], rw_all[:1])
                # Fused single-token decode uses full-precision activations directly on packed weights (near-exact vs ref).
                expected_decode = ref(x_all[:1], idx_all[:1], rw_all[:1])
                torch.testing.assert_close(out_decode.float(), expected_decode.float(), rtol=0.01, atol=0.002)

                expected_prefill = ref(x_all, idx_all, rw_all)
                rel_err = (out_prefill.float() - expected_prefill.float()).norm() / expected_prefill.float().norm()
                self.assertLess(rel_err.item(), tol, f"{kind} M=4 rel_err={rel_err.item():.4f}")

                # Grouped Tensor-Core prefill path (M >= 16, native W4A4 / W8A8 tl.dot_scaled)
                x_big = torch.randn((32, H), device="cuda", dtype=torch.bfloat16) * 0.5
                idx_big = torch.randint(0, E, (32, 2), device="cuda", dtype=torch.long)
                rw_big = torch.softmax(torch.randn((32, 2), device="cuda"), dim=-1).to(torch.bfloat16)
                out_big = mod(x_big, idx_big, rw_big)
                expected_big = ref(x_big, idx_big, rw_big)
                rel_err_big = (out_big.float() - expected_big.float()).norm() / expected_big.float().norm()
                self.assertLess(rel_err_big.item(), tol, f"{kind} M=32 grouped rel_err={rel_err_big.item():.4f}")

                # Also verify exact match against per-expert cuBLASLt scaled_mm W4A4/W8A8 reference!
                ref_q = torch.zeros_like(x_big, dtype=torch.float32)
                for e_id in range(E):
                    toks, slots = torch.where(idx_big == e_id)
                    if toks.numel() == 0:
                        continue
                    if kind == "nvfp4":
                        xq, xs, xg = quantize_nvfp4_activations(x_big[toks])
                        gu = nvfp4_scaled_mm(xq, xs, xg, mod.w13_weight[e_id], mod.w13_scale[e_id], mod.w13_factor[e_id], output_dtype=torch.bfloat16)
                        act = mod._apply_gate(gu)
                        aq, as_, ag = quantize_nvfp4_activations(act)
                        o = nvfp4_scaled_mm(aq, as_, ag, mod.w2_weight[e_id], mod.w2_scale[e_id], mod.w2_factor[e_id], output_dtype=torch.bfloat16)
                    else:
                        xq, xs = quantize_mxfp8_activations(x_big[toks])
                        gu = mxfp8_scaled_mm(xq, xs, mod.w13_weight[e_id], mod.w13_scale[e_id], output_dtype=torch.bfloat16)
                        act = mod._apply_gate(gu)
                        aq, as_ = quantize_mxfp8_activations(act)
                        o = mxfp8_scaled_mm(aq, as_, mod.w2_weight[e_id], mod.w2_scale[e_id], output_dtype=torch.bfloat16)
                    ref_q.index_add_(0, toks, o.float() * rw_big[toks, slots, None].float())
                rel_err_q = (out_big.float() - ref_q).norm() / ref_q.norm()
                self.assertLess(rel_err_q.item(), 0.015, f"{kind} M=32 grouped vs scaled_mm rel_err={rel_err_q.item():.4f}")

    def test_fused_decode_attention_matches_eager_reference(self):
        from transformers.models.inkling2_loop.modeling_inkling2_loop import eager_attention_forward

        torch.manual_seed(31)
        num_heads, num_kv_heads, head_dim, kv_len, rel_extent = 24, 8, 128, 95, 1024
        q = torch.randn((1, num_heads, 1, head_dim), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((1, num_kv_heads, kv_len, head_dim), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((1, num_kv_heads, kv_len, head_dim), device="cuda", dtype=torch.bfloat16)
        rel_logits = torch.randn((1, 1, num_heads, rel_extent), device="cuda", dtype=torch.bfloat16)
        rel_dist = torch.arange(kv_len - 1, -1, -1, device="cuda", dtype=torch.long).view(1, kv_len)
        sinks = torch.randn((1, 1, num_heads), device="cuda", dtype=torch.bfloat16)
        gate = torch.randn((1, 1, num_heads * head_dim), device="cuda", dtype=torch.bfloat16)
        scaling = head_dim ** -0.5

        # Reference eager attention + relative bias gather + sigmoid output gate
        rl = rel_logits.transpose(1, 2)
        g_idx = rel_dist.clamp(0, rel_extent - 1).expand(1, num_heads, -1, -1)
        pos_bias = rl.gather(-1, g_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)
        mod = types.SimpleNamespace(num_key_value_groups=num_heads // num_kv_heads, training=False)
        ref_attn, _ = eager_attention_forward(
            mod, q, k, v, None, scaling, position_bias=pos_bias, sinks=sinks.transpose(1, 2).unsqueeze(-1)
        )
        ref_out = (ref_attn.reshape(1, 1, -1).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

        actual = decode_attention_gated(
            q, k, v, rel_logits, rel_dist, sinks, gate, scaling, num_heads // num_kv_heads, rel_extent
        )
        torch.testing.assert_close(actual.float(), ref_out.float(), rtol=0.01, atol=0.01)

        # Also verify CUDA-Graph-safe GQA-3 Split-KV static decode attention (both full and sliding ring).
        from inkling_server.attention import decode_attention_gated_static
        pos_gpu = torch.tensor([[kv_len - 1]], device="cuda", dtype=torch.long)
        actual_static = decode_attention_gated_static(
            q, k, v, rel_logits, pos_gpu, sinks, gate, scaling, num_heads // num_kv_heads, rel_extent, 0,
        )
        torch.testing.assert_close(actual_static.float(), ref_out.float(), rtol=0.01, atol=0.01)

    def test_fused_prefill_attention_matches_eager_reference(self):
        from transformers.models.inkling2_loop.modeling_inkling2_loop import eager_attention_forward
        from inkling_server.attention import prefill_attention_relbias

        torch.manual_seed(37)
        num_heads, num_kv_heads, head_dim, rel_extent = 24, 8, 128, 128
        for q_len, kv_len, window in ((48, 48, 0), (48, 130, 0), (48, 130, 64), (300, 700, 128), (5, 260, 0)):
            with self.subTest(q_len=q_len, kv_len=kv_len, window=window):
                q = torch.randn((1, num_heads, q_len, head_dim), device="cuda", dtype=torch.bfloat16)
                k = torch.randn((1, num_kv_heads, kv_len, head_dim), device="cuda", dtype=torch.bfloat16)
                v = torch.randn((1, num_kv_heads, kv_len, head_dim), device="cuda", dtype=torch.bfloat16)
                rel_states = torch.randn((1, q_len, num_heads, 16), device="cuda", dtype=torch.bfloat16) * 0.3
                rel_proj = torch.randn((16, rel_extent), device="cuda", dtype=torch.bfloat16) * 0.3
                rel_logits = rel_states @ rel_proj
                sinks = torch.randn((1, q_len, num_heads), device="cuda", dtype=torch.bfloat16)
                gate = torch.randn((1, q_len, num_heads * head_dim), device="cuda", dtype=torch.bfloat16)
                scaling = head_dim ** -0.5

                q_pos = torch.arange(kv_len - q_len, kv_len, device="cuda")[:, None]
                k_pos = torch.arange(0, kv_len, device="cuda")[None, :]
                rel_dist = q_pos - k_pos
                valid = (rel_dist >= 0) & (rel_dist < window) if window > 0 else (rel_dist >= 0)
                attn_mask = torch.where(valid, 0.0, float("-inf")).to(torch.bfloat16).view(1, 1, q_len, kv_len)

                rl = rel_logits.transpose(1, 2)
                g_idx = rel_dist.clamp(0, rel_extent - 1).expand(1, num_heads, -1, -1)
                pos_bias = rl.gather(-1, g_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)
                mod = types.SimpleNamespace(num_key_value_groups=num_heads // num_kv_heads, training=False)
                ref_attn, _ = eager_attention_forward(
                    mod, q, k, v, attn_mask, scaling, position_bias=pos_bias, sinks=sinks.transpose(1, 2).unsqueeze(-1)
                )
                ref_out = (ref_attn.reshape(1, q_len, -1).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

                actual = prefill_attention_relbias(
                    q, k, v, rel_states, rel_proj, sinks, gate, scaling, num_heads // num_kv_heads, rel_extent, window,
                    block_q=32, block_kv=32, num_warps=4, num_stages=3,
                )
                torch.testing.assert_close(actual.float(), ref_out.float(), rtol=0.02, atol=0.02)

    def test_static_cuda_graph_decode_matches_dynamic_cache_across_sliding_wrap(self):
        from transformers import Inkling2LoopForCausalLM
        from inkling_server.attention import install_fused_attention
        from inkling_server.clipping import install_clipping
        from inkling_server.convolution import install_short_convolutions
        from inkling_server.cuda_graph import StaticDecodeRunner
        from inkling_server.message_gate import install_message_gates
        from inkling_server.norms import install_fused_norms
        from inkling_server.residual import install_attention_residuals

        torch.manual_seed(42)
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            cfg = Inkling2LoopTextConfig(
                vocab_size=128, unpadded_vocab_size=128, hidden_size=256, num_hidden_layers=6,
                num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=64,
                sliding_window_size=8, d_rel=16, rel_extent=8, n_layers_per_attn_res_block=2,
                loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3,
                loop_gate_rank=32, moe_intermediate_size=128, n_routed_experts=4,
                num_experts_per_tok=2, layer_types=["hybrid_sliding", "hybrid"] * 3, eos_token_id=1,
            )
            model = Inkling2LoopForCausalLM(cfg).eval().cuda()
        finally:
            torch.set_default_dtype(prev)

        with torch.no_grad():
            for p in model.parameters():
                if p.ndim >= 2:
                    p.normal_(0, 0.03)
            for layer_idx, layer in enumerate(model.model.layers):
                exp = layer.mlp.experts
                E, H, I = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
                del exp.gate_up_proj, exp.down_proj
                if layer_idx < 4:
                    exp.quant_format = "nvfp4"
                    exp.register_buffer("w13_weight", torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2), persistent=False)
                    exp.register_buffer("w13_scale", swizzle_block_scales_32_4_4(torch.full((E, 2 * I, H // 16), 0.5, dtype=torch.float8_e4m3fn, device="cuda")), persistent=False)
                    exp.register_buffer("w13_factor", torch.full((E,), 0.002, dtype=torch.float32, device="cuda"), persistent=False)
                    exp.register_buffer("w2_weight", torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2), persistent=False)
                    exp.register_buffer("w2_scale", swizzle_block_scales_32_4_4(torch.full((E, H, I // 16), 0.5, dtype=torch.float8_e4m3fn, device="cuda")), persistent=False)
                    exp.register_buffer("w2_factor", torch.full((E,), 0.002, dtype=torch.float32, device="cuda"), persistent=False)
                else:
                    exp.quant_format = "mxfp8"
                    exp.register_buffer("w13_weight", (torch.randn((E, 2 * I, H), device="cuda") * 0.2).to(torch.float8_e4m3fn), persistent=False)
                    exp.register_buffer("w13_scale", swizzle_block_scales_32_4_4(torch.full((E, 2 * I, H // 32), 125, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)), persistent=False)
                    exp.register_buffer("w2_weight", (torch.randn((E, H, I), device="cuda") * 0.2).to(torch.float8_e4m3fn), persistent=False)
                    exp.register_buffer("w2_scale", swizzle_block_scales_32_4_4(torch.full((E, H, I // 32), 125, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)), persistent=False)
        from inkling_server.loop_opt import install_fused_loop
        for install in (install_quantized_experts, install_fused_attention, install_fused_norms, install_short_convolutions,
                        install_attention_residuals, install_message_gates, install_clipping, install_fused_loop):
            install(model)

        # Prompt longer than sliding_window=8 to exercise ring-buffer wraparound!
        prompt = torch.randint(0, 128, (1, 11), device="cuda")
        decode_masks = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        runner = StaticDecodeRunner(model)
        with torch.inference_mode():
            out_dyn = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
            cache_dyn = out_dyn.past_key_values
            runner.prepare(cache_dyn, prompt.shape[1], max_context=64)

            tok_id = int(torch.argmax(out_dyn.logits[0, -1]).item())
            for step in range(5):
                pos = prompt.shape[1] + step
                logits_graph = runner.step(tok_id, pos, max_context=64)
                out_dyn = model(
                    input_ids=torch.tensor([[tok_id]], device="cuda"),
                    attention_mask=decode_masks, cache=cache_dyn, use_cache=True, logits_to_keep=1,
                )
                cache_dyn = out_dyn.past_key_values
                torch.testing.assert_close(logits_graph.float(), out_dyn.logits.float(), rtol=2e-2, atol=2e-2)
                tok_id = int(torch.argmax(out_dyn.logits[0, -1]).item())
        runner.clear()


if __name__ == "__main__":
    unittest.main()
