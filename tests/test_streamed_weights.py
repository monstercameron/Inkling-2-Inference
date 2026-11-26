import tempfile
import unittest

import numpy as np
import torch
from gguf import GGUFReader, dequantize

from inkling_server.quantization import BLOCK_FORMATS, dequantize_device, dequantize_file_gpu, read_file_gpu
from inkling_server.settings import LoadSettings
from inkling_server.errors import ModelLoadCancelled


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class StreamedWeightsTest(unittest.TestCase):
    def test_streamed_quantized_rows_match_reference(self):
        path = LoadSettings().model_path
        reader = GGUFReader(path)
        with open(path, "rb", buffering=0) as file:
            for kind in BLOCK_FORMATS:
                with self.subTest(kind=kind):
                    source = next(item for item in reader.tensors if int(item.tensor_type) == kind)
                    sample = source.data.reshape((-1, source.data.shape[-1]))[:4]
                    expected = dequantize(sample, source.tensor_type).reshape(-1)
                    actual = dequantize_file_gpu(file, source.data_offset, sample.nbytes, kind,
                                                 dtype=torch.float32, chunk_bytes=1024)
                    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=1e-6, atol=1e-6)
                    raw = read_file_gpu(file, source.data_offset, sample.nbytes, chunk_bytes=1000)
                    decoded = dequantize_device(raw, kind, dtype=torch.float32)
                    np.testing.assert_allclose(decoded.cpu().numpy(), expected, rtol=1e-6, atol=1e-6)

    def test_truncated_tensor_fails(self):
        with tempfile.TemporaryFile() as file:
            file.write(b"\x00" * 20)
            with self.assertRaises(EOFError):
                dequantize_file_gpu(file, 0, 22, 6, chunk_bytes=22)

    def test_cancellation_is_checked_between_chunks(self):
        class CancelAfterFirstChunk:
            checks = 0

            def is_set(self):
                self.checks += 1
                return self.checks > 2

        with tempfile.TemporaryFile() as file:
            file.write(b"\x00" * 44)
            with self.assertRaises(ModelLoadCancelled):
                dequantize_file_gpu(file, 0, 44, 6, chunk_bytes=22, cancel=CancelAfterFirstChunk())

    def test_reports_completed_quantized_bytes(self):
        updates = []
        with tempfile.TemporaryFile() as file:
            file.write(b"\x00" * 44)
            dequantize_file_gpu(file, 0, 44, 6, chunk_bytes=22, progress=updates.append)
        self.assertEqual(updates, [22, 44])

    def test_raw_copy_reports_progress_and_preserves_float_values(self):
        values = np.array([0.0, 1.5, -3.25, 17.0], dtype=np.float32)
        updates = []
        with tempfile.TemporaryFile() as file:
            file.write(values.tobytes())
            raw = read_file_gpu(file, 0, values.nbytes, chunk_bytes=5, progress=updates.append)
        np.testing.assert_array_equal(raw.view(torch.float32).cpu().numpy(), values)
        self.assertEqual(updates, [5, 10, 15, 16])

    def test_raw_copy_matches_actual_projector_formats(self):
        path = LoadSettings().projector_path
        reader = GGUFReader(path)
        with open(path, "rb", buffering=0) as file:
            for kind in (0, 30):
                with self.subTest(kind=kind):
                    source = next(item for item in reader.tensors
                                  if int(item.tensor_type) == kind and item.n_bytes >= 1024)
                    expected = source.data.view(np.uint8).reshape(-1)[:1024].copy()
                    raw = read_file_gpu(file, source.data_offset, len(expected), chunk_bytes=257)
                    np.testing.assert_array_equal(raw.cpu().numpy(), expected)

    def test_raw_copy_checks_cancellation_between_chunks(self):
        class CancelAfterFirstChunk:
            checks = 0

            def is_set(self):
                self.checks += 1
                return self.checks > 2

        with tempfile.TemporaryFile() as file:
            file.write(b"abcdefgh")
            with self.assertRaises(ModelLoadCancelled):
                read_file_gpu(file, 0, 8, chunk_bytes=4, cancel=CancelAfterFirstChunk())


if __name__ == "__main__":
    unittest.main()
