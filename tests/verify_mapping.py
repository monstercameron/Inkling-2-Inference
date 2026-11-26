import torch
from gguf import GGUFReader
from transformers import Inkling2LoopTextConfig, Inkling2LoopForCausalLM
from inkling_server.weight_map import map_name
p=r"C:\Users\mreca\Desktop\LMStudio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q4_K_M.gguf"
r=GGUFReader(p)
with torch.device("meta"):
 m=Inkling2LoopForCausalLM(Inkling2LoopTextConfig())
state=m.state_dict()
mapped=set()
for t in r.tensors:
 name=map_name(t.name)
 if name is None: print("UNMAPPED",t.name)
 else:
  mapped.add(name)
  if name not in state: print("UNKNOWN",t.name,name)
print("MISSING", sorted(set(state)-mapped))
print("tensors",len(r.tensors),"mapped parameters",len(mapped),"model parameters",len(state))
