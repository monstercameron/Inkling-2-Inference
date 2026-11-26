import torch
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopL2Clip,Inkling2LoopScaledL2Clip,Inkling2LoopLogScaledL2Clip
from inkling_server.clipping import clip
torch.manual_seed(1)
config=Inkling2LoopTextConfig()
for dtype in (torch.float32,torch.bfloat16):
 for seq in (1,3):
  x=(torch.randn(1,seq,24,128,device='cuda')*4).to(dtype)
  pos=torch.arange(12000,12000+seq,device='cuda').view(1,-1)
  for kind in ('plain','scale','log'):
   if kind=='plain':
    m=Inkling2LoopL2Clip(22.6).cuda(); a=m(x); b=clip(x,m.threshold)
   elif kind=='scale':
    m=Inkling2LoopScaledL2Clip(24,128,22.6).cuda(); m.scale.data.uniform_(0.5,1.5); a=m(x);b=clip(x,m.threshold,m.scale)
   else:
    m=Inkling2LoopLogScaledL2Clip(config,24,128,22.6).cuda();m.scale.data.uniform_(0.5,1.5);a=m(x,pos);b=clip(x,m.l2_clip.threshold,m.scale,pos,m.log_scale.log_scaling_alpha,m.log_scale.log_scaling_n_floor)
   err=float((a.float()-b.float()).abs().max())
   print(dtype,seq,kind,err,'pass',torch.allclose(a.float(),b.float(),rtol=.02,atol=.02),flush=True)
