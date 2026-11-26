import torch
from PIL import Image
from transformers import AutoProcessor
from inkling_server.vision import load_vision_model
p=r"C:\Users\mreca\Desktop\LMStudio\lmstudio-community\Inkling-2-Mini-GGUF\mmproj-Inkling-2-Mini-BF16.gguf"
assets="assets/inkling-2-mini"
m=load_vision_model(p,assets)
processor=AutoProcessor.from_pretrained(assets,local_files_only=True)
i=processor.image_processor(images=Image.new('RGB',(80,80),'red'), return_tensors='pt')
with torch.inference_mode():
 out=m(i["pixel_values"].cuda(),i["image_grid_thw"])
print('vision output',out.pooler_output.shape,'finite',torch.isfinite(out.pooler_output).all().item())
