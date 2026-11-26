"""Compare the streamed projector against independently read GGUF tensors.

Run explicitly: python -m tests.verify_vision_weights. This loads the real
projector on CUDA but does not load the language model.
"""

import numpy as np
import torch
from gguf import GGUFReader
from PIL import Image
from transformers import AutoProcessor

from inkling_server.engine import ASSETS
from inkling_server.settings import LoadSettings
from inkling_server.vision import load_vision_model, vision_name


def main():
    path = LoadSettings().projector_path
    reader = GGUFReader(path)
    model = load_vision_model(path, ASSETS)
    state = model.state_dict()
    with torch.inference_mode(), open(path, "rb", buffering=0) as file:
        for source in reader.tensors:
            target = vision_name(source.name)
            shape = tuple(int(n) for n in reversed(source.shape))
            file.seek(source.data_offset)
            data = file.read(source.n_bytes)
            if len(data) != source.n_bytes:
                raise EOFError(f"Incomplete projector tensor: {source.name}")
            kind = int(source.tensor_type)
            if kind not in (0, 30):
                raise ValueError(f"Unsupported projector tensor type: {kind}")
            dtype = np.uint8 if kind == 30 else np.float32
            expected = torch.from_numpy(np.frombuffer(data, dtype=dtype).copy()).to("cuda")
            expected = (expected.view(torch.bfloat16) if kind == 30 else expected.to(torch.bfloat16)).reshape(shape)
            if source.name == "v.patch_embd.weight":
                expected = expected.permute(0, 2, 3, 1).contiguous().reshape(state[target].shape)
            if not torch.equal(state[target], expected):
                raise AssertionError(f"Projector tensor differs: {source.name}")
        processor = AutoProcessor.from_pretrained(ASSETS, local_files_only=True)
        image = processor.image_processor(images=Image.new("RGB", (80, 80), "red"), return_tensors="pt")
        output = model(image["pixel_values"].cuda(), image["image_grid_thw"]).pooler_output
        if not torch.isfinite(output).all():
            raise AssertionError("Vision output contains a non-finite value")
    print(f"Matched {len(reader.tensors)} projector tensors; vision output shape {tuple(output.shape)} is finite.")


if __name__ == "__main__":
    main()
