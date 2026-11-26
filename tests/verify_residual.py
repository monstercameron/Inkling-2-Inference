import torch
from transformers import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopBlockAttentionResidual,Inkling2LoopMessageAttentionResidual
from inkling_server.residual import attention_residual
torch.manual_seed(2)
cfg=Inkling2LoopTextConfig()
for dtype in (torch.float32,torch.bfloat16):
 for n in (0,1,2,5,8):
  for nq in (1,3,4):
   if n==0: blocks=torch.empty(1,1,0,2304,device='cuda',dtype=dtype)
   else: blocks=torch.randn(1,1,n,2304,device='cuda',dtype=dtype)
   partial=torch.randn(1,1,2304,device='cuda',dtype=dtype)
   m=Inkling2LoopBlockAttentionResidual(cfg,nq).cuda()
   with torch.no_grad():m.query.normal_()
   ref=torch.stack(m(blocks,partial),dim=-2)
   actual=attention_residual(blocks,partial,m.query)
   err=float((ref-actual).abs().max())
   print(dtype,n,nq,err,'pass',torch.allclose(ref,actual,rtol=1e-4,atol=2e-5),flush=True)
