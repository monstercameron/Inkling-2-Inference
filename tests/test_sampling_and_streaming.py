"""Tests for FastTokenSampler GPU kernels and IncrementalTokenDecoder UTF-8 / stop-string streaming."""

import unittest
from pathlib import Path

import torch
from transformers import AutoProcessor

from inkling_server.sampling import FastTokenSampler, IncrementalTokenDecoder


class SamplingAndStreamingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = Path(__file__).resolve().parent.parent / "assets" / "inkling-2-mini"
        cls.tokenizer = AutoProcessor.from_pretrained(assets, local_files_only=True).tokenizer

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_fast_argmax_and_masked_logits(self):
        torch.manual_seed(7)
        sampler = FastTokenSampler("cuda")
        logits = torch.randn((200058,), device="cuda", dtype=torch.float32)
        logits[123456] = 12.5
        self.assertEqual(sampler.sample(logits, 0.0, 1.0), 123456)

        # With -inf mask (JSON schema enforcement)
        masked = torch.full_like(logits, -torch.inf)
        masked[42] = -3.0
        masked[99999] = -1.5
        self.assertEqual(sampler.sample(masked, 0.0, 1.0), 99999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_fast_gumbel_distribution_and_top_p(self):
        sampler = FastTokenSampler("cuda")
        # 4-token distribution embedded in a 200K vocab with -inf elsewhere
        logits = torch.full((200058,), -torch.inf, device="cuda", dtype=torch.float32)
        logits[10] = 2.0
        logits[20] = 1.0
        logits[30] = 0.0
        logits[40] = -1.0
        expected_probs = torch.softmax(torch.tensor([2.0, 1.0, 0.0, -1.0]), dim=-1)

        counts = {10: 0, 20: 0, 30: 0, 40: 0}
        rng = torch.Generator(device="cuda").manual_seed(1234)
        n = 1000
        for _ in range(n):
            tok = sampler.sample(logits, 1.0, 1.0, rng)
            self.assertIn(tok, counts)
            counts[tok] += 1
        empirical = torch.tensor([counts[k] / n for k in (10, 20, 30, 40)])
        torch.testing.assert_close(empirical, expected_probs, atol=0.05, rtol=0.15)

        # Peaked top_p (fast Triton path): top_p=0.5 should ONLY ever pick token 10 (~0.644 prob)
        for _ in range(30):
            self.assertEqual(sampler.sample(logits, 1.0, 0.5, rng), 10)

        # Multi-token nucleus (fast Triton path): top_p=0.85 covers tokens {10, 20} (0.644 + 0.237 = 0.881)
        # so tokens 30 (0.087) and 40 (0.032) must NEVER be sampled.
        nuc_counts = {10: 0, 20: 0}
        for _ in range(500):
            tok = sampler.sample(logits, 1.0, 0.85, rng)
            self.assertIn(tok, nuc_counts)
            nuc_counts[tok] += 1
        expected_nuc = expected_probs[:2] / expected_probs[:2].sum()
        empirical_nuc = torch.tensor([nuc_counts[10] / 500, nuc_counts[20] / 500])
        torch.testing.assert_close(empirical_nuc, expected_nuc, atol=0.06, rtol=0.15)

        # Ultra-flat distribution (forces full-sort fallback): uniform over 2000 tokens with top_p=0.5
        flat = torch.full((200058,), -torch.inf, device="cuda", dtype=torch.float32)
        flat[:2000] = 0.0
        tok = sampler.sample(flat, 1.0, 0.5, rng)
        self.assertTrue(0 <= tok < 2000)

    def test_incremental_decoder_utf8_and_stop_strings(self):
        # 1. Multibyte UTF-8 / emoji / code streaming matches full decode identically
        sample = "def fn(x): return f'café 🚀 日本語 {x * 2}'\n"
        ids = self.tokenizer.encode(sample, add_special_tokens=False)
        dec = IncrementalTokenDecoder(self.tokenizer)
        emitted = []
        for tid in ids:
            chunk, hit = dec.push(tid)
            self.assertFalse(hit)
            self.assertNotIn("\ufffd", chunk)
            if chunk:
                emitted.append(chunk)
        tail, hit = dec.flush()
        self.assertFalse(hit)
        if tail:
            emitted.append(tail)
        self.assertEqual("".join(emitted), sample)
        self.assertEqual(dec.full_text(), sample)
        # Verify token-by-token responsiveness (not waiting for spaces!)
        self.assertGreater(len(emitted), sample.count(" ") + 3)

        # 2. Stop string split across tokens must NOT be emitted
        text = "Alpha beta STOP_NOW trailing garbage"
        ids2 = self.tokenizer.encode(text, add_special_tokens=False)
        dec2 = IncrementalTokenDecoder(self.tokenizer, stops=["STOP_NOW"])
        out2 = []
        stopped = False
        for tid in ids2:
            chunk, hit = dec2.push(tid)
            if chunk:
                out2.append(chunk)
            if hit:
                stopped = True
                break
        self.assertTrue(stopped)
        self.assertEqual("".join(out2), "Alpha beta ")
        self.assertEqual(dec2.full_text(), "Alpha beta ")


if __name__ == "__main__":
    unittest.main()
