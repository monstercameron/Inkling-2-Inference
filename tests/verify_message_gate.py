import torch
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate
from inkling_server.message_gate import message_gate
torch.manual_seed(42)
c=Inkling2LoopTextConfig()
m=Inkling2LoopMessageGate(c).cuda()
with torch.no_grad():
 for p in m.parameters(): p.normal_(0,.01)
for dtype in [torch.float32,torch.bfloat16]:
 x=torch.randn(1,1,2304,device='cuda',dtype=dtype)
 a=torch.randn_like(x)
 ref=m(x,a)
 out=message_gate(x,a,m.down_proj.weight,m.forget_gate_proj.weight,m.message_gate_proj.weight)
 print(dtype, 'max',float((ref-out).abs().max()),'mean',float((ref-out).abs().mean()), 'pass',torch.allclose(ref,out,atol=1e-5,rtol=1e-4),flush=True)
