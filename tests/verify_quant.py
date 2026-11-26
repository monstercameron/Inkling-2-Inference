import numpy as np
import torch
from gguf import GGUFReader, dequantize
from inkling_server.quantization import dequantize_gpu
path = r"C:\Users\mreca\Desktop\LMStudio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q4_K_M.gguf"
r = GGUFReader(path)
for kind in (6, 8, 12, 14):
    t = next(t for t in r.tensors if int(t.tensor_type) == kind)
    rows = t.data.reshape((-1, t.data.shape[-1]))[:2].copy()
    ref = dequantize(rows, t.tensor_type)
    actual = dequantize_gpu(rows, kind, dtype=torch.float32).cpu().numpy().reshape(ref.shape)
    print(t.name, str(t.tensor_type), ref.shape, 'max_error', np.max(np.abs(actual-ref)), 'equal',np.allclose(actual,ref,atol=1e-5,rtol=1e-5))
