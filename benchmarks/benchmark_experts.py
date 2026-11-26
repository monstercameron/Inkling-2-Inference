import time, torch
from inkling_server.expert_kernels import decode_experts
torch.manual_seed(55)
H,I,E,K=2304,1152,8,8
x=torch.randn(1,H,device="cuda",dtype=torch.bfloat16)
a=torch.randn(E,2*I,H,device="cuda",dtype=torch.bfloat16)*.01
b=torch.randn(E,H,I,device="cuda",dtype=torch.bfloat16)*.01
ids=torch.randperm(E,device="cuda")
w=torch.rand(K,device="cuda")
def reference():
 p=torch.bmm(a.index_select(0,ids),x.expand(K,-1).unsqueeze(-1)).squeeze(-1)
 g,u=p.chunk(2,-1)
 act=(4*torch.tanh(g.float()/4)*torch.sigmoid(g.float())*25*torch.tanh(u.float()/25)).bfloat16()
 return (torch.bmm(b.index_select(0,ids),act.unsqueeze(-1)).squeeze(-1).float()*w[:,None]).sum(0,keepdim=True).bfloat16()
def kernel():return decode_experts(x,ids,w,a,b)
ref=reference(); actual=kernel()
print('maxerr',float((ref.float()-actual.float()).abs().max()),'meanerr',float((ref.float()-actual.float()).abs().mean()))
for name,fn in [('gather',reference),('triton',kernel)]:
 for i in range(2):fn()
 torch.cuda.synchronize();s=time.perf_counter()
 for i in range(10):fn()
 torch.cuda.synchronize();print(name,round((time.perf_counter()-s)*100,2),'ms',flush=True)
