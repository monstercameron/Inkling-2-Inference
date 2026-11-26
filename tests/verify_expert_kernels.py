import torch,time
from inkling_server.expert_kernels import decode_experts
torch.manual_seed(55)
H,I,E,K=256,128,8,4
x=torch.randn(1,H,device="cuda",dtype=torch.bfloat16)
a=torch.randn(E,2*I,H,device="cuda",dtype=torch.bfloat16)*.03
b=torch.randn(E,H,I,device="cuda",dtype=torch.bfloat16)*.03
ids=torch.tensor([7,2,0,5],device="cuda")
w=torch.tensor([.1,.2,.3,.4],device="cuda")
selected=a.index_select(0,ids)
p=torch.bmm(selected,x.expand(K,-1).unsqueeze(-1)).squeeze(-1)
g,u=p.chunk(2,-1)
act=(4*torch.tanh(g.float()/4)*torch.sigmoid(g.float())*25*torch.tanh(u.float()/25)).to(torch.bfloat16)
ref=(torch.bmm(b.index_select(0,ids),act.unsqueeze(-1)).squeeze(-1).float()*w[:,None]).sum(0,keepdim=True).bfloat16()
out=decode_experts(x,ids,w,a,b)
print('max',float((ref.float()-out.float()).abs().max()),'allclose',bool(torch.allclose(ref.float(),out.float(),atol=.001,rtol=.03)),flush=True)
