import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch

from inkling_server.weights import _read_compact_expert, load_text_model


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CompactLoaderTest(unittest.TestCase):
    def test_reads_supported_expert_layouts(self):
        for name, kind, encoded in (("ffn_gate_up_exps.weight", 12, 144),
                                    ("ffn_down_exps.weight", 6, 176),
                                    ("ffn_down_exps.weight", 8, 272)):
            with self.subTest(kind=kind), tempfile.TemporaryFile() as file:
                expected_shape = (2, 4, 256)
                source = SimpleNamespace(name=name, tensor_type=kind, shape=(256, 4, 2),
                                         data_offset=0, n_bytes=2 * 4 * encoded)
                data = bytes(i % 251 for i in range(source.n_bytes))
                file.write(data)
                progress = []
                actual = _read_compact_expert(file, source, expected_shape, progress=progress.append)
                self.assertEqual(tuple(actual.shape), (2, 4, encoded))
                self.assertEqual(actual.dtype, torch.uint8)
                self.assertEqual(actual.cpu().numpy().tobytes(), data)
                self.assertEqual(progress[-1], len(data))

    def test_rejects_invalid_layouts_before_reading(self):
        with tempfile.TemporaryFile() as file:
            source = SimpleNamespace(name="ffn_gate_up_exps.weight", tensor_type=8,
                                     shape=(256, 4, 2), data_offset=0, n_bytes=1152)
            with self.assertRaisesRegex(ValueError, "format"):
                _read_compact_expert(file, source, (2, 4, 256))
            source.tensor_type = 12
            with self.assertRaisesRegex(ValueError, "shape"):
                _read_compact_expert(file, source, (2, 8, 256))
            source.n_bytes = 1151
            with self.assertRaisesRegex(ValueError, "size"):
                _read_compact_expert(file, source, (2, 4, 256))

    def test_text_loader_connects_compact_experts_only_when_requested(self):
        config = SimpleNamespace(num_hidden_layers=1, hidden_size=256, n_routed_experts=2,
                                 num_experts_per_tok=2, moe_intermediate_size=32,
                                 sliding_window_size=8, loop_layer_index_start=6,
                                 loop_layer_index_end=18, loop_num_passes=3, loop_gate_rank=4)
        fields = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 1,
                  "inkling2_loop.embedding_length": 256, "inkling2_loop.expert_count": 2,
                  "inkling2_loop.expert_used_count": 2, "inkling2_loop.expert_feed_forward_length": 32,
                  "inkling2_loop.attention.sliding_window": 8, "inkling2_loop.loop.start": 6,
                  "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3,
                  "inkling2_loop.loop.gate_rank": 4}

        class TinyModel(torch.nn.Module):
            def __init__(self, _):
                super().__init__()
                self.model = torch.nn.Module()
                layer = torch.nn.Module()
                layer.mlp = torch.nn.Module()
                layer.mlp.experts = torch.nn.Module()
                layer.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(2, 64, 256))
                layer.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(2, 256, 32))
                self.model.layers = torch.nn.ModuleList([layer])
                self.model.message_input = torch.nn.Module()
                self.model.message_input.query = torch.nn.Parameter(torch.empty(12, 4, 256))

        with tempfile.TemporaryDirectory() as directory, open(Path(directory) / "fake.gguf", "w+b") as file:
            tensors = []
            def add(name, kind, shape, size):
                offset = file.tell()
                file.write(bytes(size))
                tensors.append(SimpleNamespace(name=name, tensor_type=kind, shape=shape,
                                               data_offset=offset, n_bytes=size))
            add("blk.0.ffn_gate_up_exps.weight", 12, (256, 64, 2), 2 * 64 * 144)
            add("blk.0.ffn_down_exps.weight", 6, (32, 256, 2), 2 * 256 * 22)
            for layer in range(6, 18):
                add(f"blk.{layer}.loop_msg_query.weight", 0, (256, 4), 256 * 4 * 4)
            file.flush()
            reader = SimpleNamespace(tensors=tensors,
                                     get_field=lambda name: SimpleNamespace(contents=lambda: fields[name]))
            with patch("inkling_server.weights.GGUFReader", return_value=reader), \
                 patch("inkling_server.weights.Inkling2LoopTextConfig", return_value=config), \
                 patch("inkling_server.weights.Inkling2LoopForCausalLM", TinyModel):
                updates = []
                compact = load_text_model(file.name, compact_experts=True,
                                          progress=lambda done, total: updates.append((done, total)))
                expert = compact.model.layers[0].mlp.experts
                self.assertEqual((expert.gate_up_proj.dtype, tuple(expert.gate_up_proj.shape)),
                                 (torch.uint8, (2, 64, 144)))
                self.assertEqual((expert.down_proj.dtype, tuple(expert.down_proj.shape)),
                                 (torch.uint8, (2, 256, 22)))
                self.assertEqual((expert.gate_up_proj_kind, expert.down_proj_kind), (12, 6))
                self.assertEqual(updates[-1][0], updates[-1][1])
                self.assertEqual([done for done, _ in updates], sorted(done for done, _ in updates))
                expanded = load_text_model(file.name)
                expert = expanded.model.layers[0].mlp.experts
                self.assertEqual(expert.gate_up_proj.dtype, torch.bfloat16)
                self.assertEqual(tuple(expert.gate_up_proj.shape), (2, 64, 256))
                self.assertFalse(hasattr(expert, "gate_up_proj_kind"))


if __name__ == "__main__":
    unittest.main()
