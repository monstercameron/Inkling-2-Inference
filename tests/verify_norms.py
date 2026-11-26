import torch
from inkling_server.norms import rms_norm
torch.manual_seed(17)
for dtype in [torch.float32,torch.bfloat16]:
 for shape in [(1,1,2304),(1,7,3,2304),(6,2304)]:
  x=torch.randn(shape,device='cuda',dtype=dtype)
  weight=torch.randn(2304,device='cuda')
  for w in [None,weight]:
   ref=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)
   if w is not None:ref*=w
   ref=ref.to(dtype)
   got=rms_norm(x,w,1e-6)
   print(dtype,shape,w is not None,'maxerr',float((ref.float()-got.float()).abs().max()),'pass',torch.allclose(ref.float(),got.float(),rtol=.01,atol=.01))
