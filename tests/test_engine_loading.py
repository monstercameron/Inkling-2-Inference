import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from inkling_server.engine import InklingEngine
from inkling_server.errors import ModelLoadCancelled


class EngineLoadingTest(unittest.TestCase):
    def test_compact_mode_is_internal_and_defaults_to_expanded(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.gguf"
            vision_path = Path(directory) / "vision.gguf"
            model_path.write_bytes(b"model")
            vision_path.write_bytes(b"vision")
            settings = SimpleNamespace(model_path=str(model_path), projector_path=str(vision_path),
                                       gpu_memory_fraction=0.9)
            processor = SimpleNamespace(tokenizer=object())
            installers = ("install_decode_dispatch", "install_fused_norms", "install_short_convolutions",
                          "install_attention_residuals", "install_message_gates", "install_clipping")
            with patch("inkling_server.engine.torch.cuda.is_available", return_value=True), \
                 patch("inkling_server.engine.torch.cuda.empty_cache"), \
                 patch("inkling_server.engine.AutoProcessor.from_pretrained", return_value=processor), \
                 patch("inkling_server.engine.load_text_model", return_value=object()) as text_loader, \
                 patch("inkling_server.engine.load_vision_model", return_value=object()), \
                 patch.multiple("inkling_server.engine", **{name: lambda model: None for name in installers}):
                for compact in (False, True):
                    with self.subTest(compact=compact):
                        engine = InklingEngine(settings, compact_experts=compact)
                        progress = []
                        engine.on_load_progress = progress.append
                        with patch.object(engine, "_configure_memory"):
                            engine.load(threading.Event())
                        self.assertEqual(text_loader.call_args.kwargs["compact_experts"], compact)
                        self.assertIsNotNone(engine.model)
                        self.assertIsNotNone(engine.vision)
                        self.assertEqual(progress[-1]["stage"], "Finishing model setup")
                        engine.unload()
                        self.assertIsNone(engine.model)
                        self.assertIsNone(engine.vision)
                self.assertFalse(InklingEngine(settings)._compact_experts)

    def test_pre_cancelled_load_does_not_start_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            path.write_bytes(b"model")
            settings = SimpleNamespace(model_path=str(path), projector_path=str(path), gpu_memory_fraction=0.9)
            engine = InklingEngine(settings, compact_experts=True)
            cancel = threading.Event()
            cancel.set()
            with patch("inkling_server.engine.torch.cuda.is_available", return_value=True), \
                 patch("inkling_server.engine.torch.cuda.empty_cache"), \
                 patch("inkling_server.engine.AutoProcessor.from_pretrained", return_value=SimpleNamespace(tokenizer=object())), \
                 patch("inkling_server.engine.load_text_model") as text_loader, \
                 patch.object(engine, "_configure_memory"):
                with self.assertRaises(ModelLoadCancelled):
                    engine.load(cancel)
                text_loader.assert_not_called()
                self.assertIsNone(engine.processor)


if __name__ == "__main__":
    unittest.main()
