import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from inkling_server.engine import InklingEngine, MAX_IMAGE_BYTES, _download_image_bytes, _validate_remote_image_url
from inkling_server.errors import ModelLoadCancelled


class EngineLoadingTest(unittest.TestCase):
    def test_loads_safetensors_checkpoint_and_installs_quantized_kernels(self):
        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "model-00001-of-00001.safetensors"
            ckpt.write_bytes(b"placeholder")
            settings = SimpleNamespace(model_path=str(ckpt), gpu_memory_fraction=0.9)
            processor = SimpleNamespace(tokenizer=object())
            installers = ("install_quantized_experts", "install_fused_attention", "install_fused_norms", "install_short_convolutions",
                          "install_attention_residuals", "install_message_gates", "install_clipping")
            with patch("inkling_server.engine.torch.cuda.is_available", return_value=True), \
                 patch("inkling_server.engine.torch.cuda.empty_cache"), \
                 patch("inkling_server.engine.AutoProcessor.from_pretrained", return_value=processor), \
                 patch("inkling_server.engine.load_checkpoint", return_value=(object(), object())) as loader, \
                 patch.multiple("inkling_server.engine", **{name: lambda model: None for name in installers}):
                engine = InklingEngine(settings)
                progress = []
                engine.on_load_progress = progress.append
                with patch.object(engine, "_configure_memory"):
                    engine.load(threading.Event())
                self.assertEqual(loader.call_args.args[0], str(ckpt))
                self.assertIsNotNone(engine.model)
                self.assertIsNotNone(engine.vision)
                self.assertEqual(progress[-1]["stage"], "Finishing model setup")
                engine.unload()
                self.assertIsNone(engine.model)
                self.assertIsNone(engine.vision)

    def test_pre_cancelled_load_does_not_start_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "model-00001-of-00001.safetensors"
            ckpt.write_bytes(b"placeholder")
            settings = SimpleNamespace(model_path=str(ckpt), gpu_memory_fraction=0.9)
            engine = InklingEngine(settings)
            cancel = threading.Event()
            cancel.set()
            with patch("inkling_server.engine.torch.cuda.is_available", return_value=True), \
                 patch("inkling_server.engine.torch.cuda.empty_cache"), \
                 patch("inkling_server.engine.AutoProcessor.from_pretrained", return_value=SimpleNamespace(tokenizer=object())), \
                 patch("inkling_server.engine.load_checkpoint") as loader, \
                 patch.object(engine, "_configure_memory"):
                with self.assertRaises(ModelLoadCancelled):
                    engine.load(cancel)
                loader.assert_not_called()
                self.assertIsNone(engine.processor)


class ImageLoadingSafetyTest(unittest.TestCase):
    def test_rejects_local_and_private_image_urls(self):
        for url in (
            "http://127.0.0.1:8297/api/status",
            "http://localhost:8297/",
            "http://[::1]:8297/",
            "http://[::ffff:127.0.0.1]/img.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/secret.png",
            "file:///C:/Windows/win.ini",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _validate_remote_image_url(url)

    def test_rejects_dns_resolving_to_private_ip(self):
        fake_addr = [(2, 1, 6, "", ("127.0.0.1", 80))]
        with patch("inkling_server.engine.socket.getaddrinfo", return_value=fake_addr):
            with self.assertRaisesRegex(ValueError, "local or private"):
                _validate_remote_image_url("http://rebind.example/pic.png")

    def test_download_enforces_size_limit_and_blocks_private_redirects(self):
        class FakeStream:
            def __init__(self, status=200, headers=None, chunks=()):
                self.status_code = status
                self.headers = headers or {}
                self._chunks = chunks
                self.is_redirect = 300 <= status < 400

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def iter_bytes(self):
                yield from self._chunks

        class FakeClient:
            def __init__(self, responses):
                self._responses = list(responses)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method, url):
                return self._responses.pop(0)

        public_addr = [(2, 1, 6, "", ("93.184.216.34", 443))]
        with patch("inkling_server.engine.socket.getaddrinfo", return_value=public_addr):
            # Rejects oversized Content-Length before reading body
            with patch("inkling_server.engine.httpx.Client", return_value=FakeClient([FakeStream(headers={"content-length": "2048"})])):
                with self.assertRaisesRegex(ValueError, "size limit"):
                    _download_image_bytes("https://example.com/big.png", max_bytes=1024)
            # Rejects oversized streamed body without Content-Length
            with patch("inkling_server.engine.httpx.Client", return_value=FakeClient([FakeStream(chunks=[b"a" * 600, b"b" * 600])])):
                with self.assertRaisesRegex(ValueError, "size limit"):
                    _download_image_bytes("https://example.com/stream.png", max_bytes=1024)
            # Rejects redirect from public URL to loopback
            with patch("inkling_server.engine.httpx.Client", return_value=FakeClient([FakeStream(status=302, headers={"location": "http://127.0.0.1:8297/api/status"})])):
                with self.assertRaisesRegex(ValueError, "local or private"):
                    _download_image_bytes("https://example.com/redirect.png", max_bytes=1024)

    def test_rejects_oversized_base64_data_url(self):
        engine = InklingEngine(SimpleNamespace())
        oversized = "data:image/png;base64," + ("A" * ((MAX_IMAGE_BYTES * 4 // 3) + 32))
        with self.assertRaisesRegex(ValueError, "size limit"):
            engine._load_image(oversized)


if __name__ == "__main__":
    unittest.main()
