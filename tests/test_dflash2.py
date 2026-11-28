"""CPU unit tests (good-path + negative/boundary paths) for the DFlash 2 speculative decoding engine and tail-skip presets."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inkling_server.dflash2 import (
    DFlash2Config,
    DFlash2Drafter,
    apply_logit_softcap,
    grouped_dynamic_causal_conv,
    resolve_dflash2_path,
    sampling_probs,
    verify_speculative_block,
)

try:
    import torch
    from safetensors.torch import save_file
    from inkling_server.loop_opt import get_tail_skip_config
    _HAS_TORCH = True
except Exception:
    torch = None
    save_file = None
    get_tail_skip_config = None
    _HAS_TORCH = False


def _make_tiny_config(**overrides) -> dict:
    base = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0},
        "sliding_window": 16,
        "vocab_size": 64,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 60,
            "conv_kernel_size": 2,
            "conv_group_size": 8,
            "selector_rank": 16,
            "selector_top_k": 8,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    base.update(overrides)
    return base


def _write_tiny_checkpoint(root: Path, cfg_dict: dict, drop_key: str | None = None):
    cfg = DFlash2Config.from_dict(cfg_dict)
    (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    h = cfg.hidden_size
    ff = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    dyn_dim = 2 * cfg.conv_kernel_size * (h // cfg.conv_group_size)
    torch.manual_seed(7)
    tensors = {
        "fc.weight": torch.randn((h, len(cfg.target_layer_ids) * h), dtype=torch.bfloat16) * 0.05,
        "hidden_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": torch.randn((cfg.selector_rank, h), dtype=torch.bfloat16) * 0.05,
        "candidate_selector.predecessor_codebook": torch.randn((cfg.vocab_size, cfg.selector_rank), dtype=torch.bfloat16) * 0.05,
        "candidate_selector.successor_codebook": torch.randn((cfg.vocab_size, cfg.selector_rank), dtype=torch.bfloat16) * 0.05,
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        tensors[p + "input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[p + "attention_conv.base_kernel"] = torch.randn((2, cfg.conv_kernel_size, h), dtype=torch.bfloat16) * 0.1
        tensors[p + "attention_conv.kernel_projection.weight"] = torch.randn((dyn_dim, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "mlp_conv.base_kernel"] = torch.randn((2, cfg.conv_kernel_size, h), dtype=torch.bfloat16) * 0.1
        tensors[p + "mlp_conv.kernel_projection.weight"] = torch.randn((dyn_dim, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "self_attn.q_proj.weight"] = torch.randn((q_dim, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "self_attn.k_proj.weight"] = torch.randn((kv_dim, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "self_attn.v_proj.weight"] = torch.randn((kv_dim, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "self_attn.o_proj.weight"] = torch.randn((h, q_dim), dtype=torch.bfloat16) * 0.05
        tensors[p + "self_attn.q_norm.weight"] = torch.ones(cfg.head_dim, dtype=torch.bfloat16)
        tensors[p + "self_attn.k_norm.weight"] = torch.ones(cfg.head_dim, dtype=torch.bfloat16)
        tensors[p + "mlp.gate_proj.weight"] = torch.randn((ff, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "mlp.up_proj.weight"] = torch.randn((ff, h), dtype=torch.bfloat16) * 0.05
        tensors[p + "mlp.down_proj.weight"] = torch.randn((h, ff), dtype=torch.bfloat16) * 0.05
    if drop_key:
        tensors.pop(drop_key, None)
    save_file(tensors, str(root / "model.safetensors"))


class TestDFlash2ConfigAndPaths(unittest.TestCase):
    def test_config_from_dict_good_and_negative(self):
        cfg = DFlash2Config.from_dict(_make_tiny_config())
        self.assertEqual(cfg.block_size, 4)
        self.assertEqual(cfg.target_layer_ids, (5, 23, 41, 48))
        self.assertEqual(cfg.selector_softcap_mode, "after_correction")

        with self.assertRaises(ValueError):
            DFlash2Config.from_dict("not-a-dict")
        with self.assertRaises(ValueError):
            DFlash2Config.from_dict({"dflash_config": "bad"})
        with self.assertRaises(ValueError):
            DFlash2Config.from_dict({"dflash_config": {"target_layer_ids": []}})
        with self.assertRaises(ValueError):
            DFlash2Config.from_dict({"dflash_config": {"selector_softcap_mode": "invalid"}})
        with self.assertRaises(ValueError):
            DFlash2Config.from_dict({"dflash_config": {"block_size": 1}})
        with self.assertRaises(ValueError):
            DFlash2Config.from_dict({"hidden_size": 30, "dflash_config": {"conv_group_size": 16}})

    def test_resolve_dflash2_path_discovery_and_disable(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "Inkling-2-Mini-DFlash2"
            d.mkdir()
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"")

            # Explicit folder & file paths resolve cleanly
            self.assertEqual(resolve_dflash2_path(explicit_path=d), (d / "config.json", d / "model.safetensors"))
            self.assertEqual(
                resolve_dflash2_path(explicit_path=d / "model.safetensors"),
                (d / "config.json", d / "model.safetensors"),
            )
            # Sibling discovery next to model_path works
            self.assertEqual(
                resolve_dflash2_path(model_path=Path(tmp) / "Inkling-2-Mini"),
                (d / "config.json", d / "model.safetensors"),
            )
            # Env var INKLING_DFLASH2=0 disables discovery even when explicit path exists
            with patch.dict(os.environ, {"INKLING_DFLASH2": "0"}):
                self.assertIsNone(resolve_dflash2_path(explicit_path=d))
            # Missing directory returns None
            with tempfile.TemporaryDirectory() as empty_tmp:
                with patch.dict(os.environ, {"INKLING_MODELS_DIR": empty_tmp, "INKLING_DFLASH2_PATH": ""}, clear=False):
                    self.assertIsNone(resolve_dflash2_path(model_path=Path(empty_tmp) / "missing"))

    def test_load_settings_speculative_and_turbo_validation(self):
        from pydantic import ValidationError
        from inkling_server.settings import LoadSettings

        # Good defaults and explicit values
        defaults = LoadSettings()
        self.assertTrue(defaults.speculative_decoding)
        self.assertEqual(defaults.draft_model_path, "")
        self.assertEqual(defaults.turbo_mode, "off")

        custom = LoadSettings(
            speculative_decoding=False,
            draft_model_path="/models/Inkling-2-Mini-DFlash2",
            turbo_mode="turbo-max",
        )
        self.assertFalse(custom.speculative_decoding)
        self.assertEqual(custom.draft_model_path, "/models/Inkling-2-Mini-DFlash2")
        self.assertEqual(custom.turbo_mode, "turbo-max")

        # Empty/None turbo_mode normalizes cleanly to "off" for backwards compatibility
        legacy = LoadSettings.model_validate({"turbo_mode": "", "draft_model_path": None})
        self.assertEqual(legacy.turbo_mode, "off")
        self.assertEqual(legacy.draft_model_path, "")

        # Negative paths: unsupported turbo_mode and overlong draft_model_path are rejected
        with self.assertRaises(ValidationError):
            LoadSettings(turbo_mode="turbo-ultra")
        with self.assertRaises(ValidationError):
            LoadSettings(draft_model_path="x" * 1001)

    @unittest.skipUnless(_HAS_TORCH, "torch not installed in lightweight CI")
    def test_tail_skip_presets(self):
        self.assertIsNone(get_tail_skip_config("off"))
        self.assertIsNone(get_tail_skip_config("unknown"))
        turbo = get_tail_skip_config("turbo")
        self.assertEqual(turbo["first_rank"], 6)
        self.assertFalse(turbo["renorm"])
        self.assertIn(30, turbo["visits"])
        self.assertNotIn(29, turbo["visits"])
        tmax = get_tail_skip_config("turbo-max")
        self.assertEqual(tmax["first_rank"], 5)
        self.assertTrue(tmax["renorm"])
        self.assertEqual(len(tmax["visits"]), 48)


@unittest.skipUnless(_HAS_TORCH, "torch not installed in lightweight CI")
class TestDFlash2MathAndVerification(unittest.TestCase):
    def test_grouped_dynamic_causal_conv_exact_2tap(self):
        # Verify causal 2-tap group conv against manual elementwise formula
        x = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]])  # [1, 2, 4]
        base = torch.tensor([[0.5, 0.5, 1.0, 1.0], [0.25, 0.25, 0.5, 0.5]])  # [2, 4]
        dyn = torch.tensor([[[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]])  # [1, 2, 2, 2]
        out = grouped_dynamic_causal_conv(x, dyn, base, group_size=2)
        # t=0: only lag 0
        self.assertTrue(torch.allclose(out[0, 0, :2], (0.5 + 0.1) * x[0, 0, :2]))
        self.assertTrue(torch.allclose(out[0, 0, 2:], (1.0 + 0.2) * x[0, 0, 2:]))
        # t=1: lag 0 + lag 1
        exp_t1_g0 = (0.5 + 0.5) * x[0, 1, :2] + (0.25 + 0.7) * x[0, 0, :2]
        exp_t1_g1 = (1.0 + 0.6) * x[0, 1, 2:] + (0.5 + 0.8) * x[0, 0, 2:]
        self.assertTrue(torch.allclose(out[0, 1, :2], exp_t1_g0))
        self.assertTrue(torch.allclose(out[0, 1, 2:], exp_t1_g1))

        # Residual fusion check
        res = torch.ones_like(x) * 3.0
        out_res = grouped_dynamic_causal_conv(x, dyn, base, group_size=2, residual=res)
        self.assertTrue(torch.allclose(out_res, out + res))

    def test_softcap_and_sampling_probs_validation(self):
        x = torch.tensor([-1000.0, 0.0, 1000.0])
        capped = apply_logit_softcap(x, 30.0)
        self.assertTrue(torch.allclose(capped, torch.tensor([-30.0, 0.0, 30.0])))
        self.assertTrue(torch.equal(apply_logit_softcap(x, 0.0), x))

        probs = sampling_probs(torch.tensor([[10.0, 0.0, -10.0]]), temperature=1.0, top_p=0.5)
        self.assertAlmostEqual(float(probs[0, 0]), 1.0, places=5)
        with self.assertRaises(ValueError):
            sampling_probs(torch.zeros((1, 4)), temperature=0.0)
        with self.assertRaises(ValueError):
            sampling_probs(torch.zeros((1, 4)), temperature=1.0, top_p=0.0)

    def test_verify_speculative_block_greedy_all_cases(self):
        # 3 draft tokens -> target_logits shape [4, 8]
        logits = torch.zeros((4, 8))
        logits[0, 2] = 10.0
        logits[1, 5] = 10.0
        logits[2, 1] = 10.0
        logits[3, 7] = 10.0

        # Full acceptance (3/3 -> bonus = 7)
        acc, bonus = verify_speculative_block(torch.tensor([2, 5, 1]), logits, temperature=0.0)
        self.assertEqual((acc, bonus), (3, 7))

        # Partial acceptance (1/3 -> bonus = 5)
        acc, bonus = verify_speculative_block(torch.tensor([2, 4, 1]), logits, temperature=0.0)
        self.assertEqual((acc, bonus), (1, 5))

        # Zero acceptance (0/3 -> bonus = 2)
        acc, bonus = verify_speculative_block(torch.tensor([0, 5, 1]), logits, temperature=0.0)
        self.assertEqual((acc, bonus), (0, 2))

        # Invalid target_logits shape raises ValueError
        with self.assertRaises(ValueError):
            verify_speculative_block(torch.tensor([2, 5, 1]), torch.zeros((3, 8)), temperature=0.0)

    def test_verify_speculative_block_stochastic_exact_distribution(self):
        # When target puts ~100% probability on token 3 and draft puts ~100% on token 1,
        # rejection sampling MUST reject draft token 1 and resample bonus = 3!
        logits = torch.full((3, 6), -20.0)
        logits[0, 3] = 20.0
        logits[1, 4] = 20.0
        logits[2, 5] = 20.0
        draft_toks = torch.tensor([1, 4])
        cands = torch.tensor([[1, 2], [4, 0]])
        dprobs = torch.tensor([[0.99, 0.01], [0.99, 0.01]])
        gen = torch.Generator().manual_seed(123)
        acc, bonus = verify_speculative_block(
            draft_toks, logits, temperature=1.0, top_p=1.0,
            draft_candidates=cands, draft_probs=dprobs, generator=gen,
        )
        self.assertEqual((acc, bonus), (0, 3))

        # When target matches draft identically -> full accept + bonus from final slot!
        logits2 = torch.full((3, 6), -20.0)
        logits2[0, 1] = 20.0
        logits2[1, 4] = 20.0
        logits2[2, 5] = 20.0
        acc2, bonus2 = verify_speculative_block(
            draft_toks, logits2, temperature=1.0, top_p=1.0,
            draft_candidates=cands, draft_probs=dprobs, generator=gen,
        )
        self.assertEqual((acc2, bonus2), (2, 5))

        # Missing draft_probs in stochastic mode raises ValueError
        with self.assertRaises(ValueError):
            verify_speculative_block(draft_toks, logits2, temperature=0.8, draft_probs=None)


@unittest.skipUnless(_HAS_TORCH, "torch/safetensors not installed in lightweight CI")
class TestDFlash2DrafterEndToEndCPU(unittest.TestCase):
    def test_load_ingest_draft_greedy_and_stochastic_and_wraparound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dict = _make_tiny_config()
            _write_tiny_checkpoint(root, cfg_dict)

            drafter = DFlash2Drafter.from_pretrained(root / "config.json", root / "model.safetensors", device="cpu", dtype=torch.float32)
            cfg = drafter.cfg
            embed_table = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.1
            lm_head_w = torch.randn((cfg.vocab_size - 4, cfg.hidden_size), dtype=torch.float32) * 0.1
            embed_fn = lambda ids: embed_table[ids]

            # Ingest longer than sliding_window to verify ring truncation & wraparound cleanly
            taps = [torch.randn((1, 24, cfg.hidden_size), dtype=torch.float32) for _ in range(4)]
            drafter.ingest_context(taps, start_pos=0)
            self.assertEqual(drafter.ctx_hi, 24)
            self.assertEqual(drafter.ctx_lo, 24 - cfg.sliding_window)

            # Greedy draft (restricts to valid_vocab_size = 60)
            toks, cands, probs = drafter.draft_block(
                anchor_token_id=5, start_pos=24,
                target_embed_fn=embed_fn, target_lm_head_weight=lm_head_w,
                temperature=0.0, valid_vocab_size=60,
            )
            self.assertEqual(toks.shape, (cfg.block_size - 1,))
            self.assertEqual(cands.shape, (cfg.block_size - 1, cfg.selector_top_k))
            self.assertIsNone(probs)
            self.assertTrue(bool((toks >= 0).all() and (toks < 60).all()))

            # Stochastic draft produces valid normalized probability rows over top-K candidates
            gen = torch.Generator().manual_seed(42)
            toks_s, cands_s, probs_s = drafter.draft_block(
                anchor_token_id=5, start_pos=24,
                target_embed_fn=embed_fn, target_lm_head_weight=lm_head_w,
                temperature=0.8, valid_vocab_size=60, generator=gen,
            )
            self.assertEqual(toks_s.shape, (cfg.block_size - 1,))
            self.assertIsNotNone(probs_s)
            self.assertTrue(torch.allclose(probs_s.sum(dim=-1), torch.ones(cfg.block_size - 1), atol=1e-5))

            # Incremental step ingest (wrapping past ring_cap)
            step_taps = torch.randn((4, 1, cfg.block_size, cfg.hidden_size), dtype=torch.float32)
            drafter.ingest_step(step_taps, start_pos=24, num_valid=3)
            self.assertEqual(drafter.ctx_hi, 27)

            # Reset clears context
            drafter.reset()
            self.assertEqual((drafter.ctx_lo, drafter.ctx_hi), (0, 0))

    def test_negative_missing_files_and_missing_tensor_and_bad_taps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                DFlash2Drafter.from_pretrained(root / "no_cfg.json", root / "no_w.safetensors", device="cpu")
            (root / "config.json").write_text(json.dumps(_make_tiny_config()), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                DFlash2Drafter.from_pretrained(root / "config.json", root / "no_w.safetensors", device="cpu")

            # Missing required tensor raises KeyError
            _write_tiny_checkpoint(root, _make_tiny_config(), drop_key="fc.weight")
            with self.assertRaises(KeyError):
                DFlash2Drafter.from_pretrained(root / "config.json", root / "model.safetensors", device="cpu", dtype=torch.float32)

            # Bad tap count raises ValueError
            _write_tiny_checkpoint(root, _make_tiny_config())
            drafter = DFlash2Drafter.from_pretrained(root / "config.json", root / "model.safetensors", device="cpu", dtype=torch.float32)
            with self.assertRaises(ValueError):
                drafter.ingest_context([torch.zeros((1, 2, 32))], start_pos=0)


if __name__ == "__main__":
    unittest.main()
