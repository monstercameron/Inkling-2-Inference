import torch
from PIL import Image
from transformers import AutoProcessor
from inkling_server.engine import ASSETS
from inkling_server.settings import LoadSettings
from inkling_server.weights import load_checkpoint

text_model, vision_model = load_checkpoint(LoadSettings().model_path, ASSETS)
try:
    processor = AutoProcessor.from_pretrained(ASSETS, local_files_only=True)
    inputs = processor.image_processor(images=Image.new("RGB", (80, 80), "red"), return_tensors="pt")
    with torch.inference_mode():
        out = vision_model(inputs["pixel_values"].cuda(), inputs["image_grid_thw"])
    print("vision output", out.pooler_output.shape, "finite", torch.isfinite(out.pooler_output).all().item())
finally:
    del text_model, vision_model
    torch.cuda.empty_cache()
