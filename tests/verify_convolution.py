import torch,torch.nn.functional as F,math
from inkling_server.convolution import short_conv
torch.manual_seed(13)
for dtype in [torch.float32,torch.bfloat16]:
 x=torch.randn(2,1,2304,device="cuda",dtype=dtype)
 state=torch.randn(2,2304,4,device="cuda",dtype=torch.float32)
 w=torch.randn(2304,1,4,device="cuda",dtype=torch.float32)
 saved=state.clone()
 cat=torch.cat((saved,x.float().transpose(1,2)),dim=-1)
 ref=(F.conv1d(cat,w,groups=2304)[...,-1:].transpose(1,2)+x.float())/math.sqrt(5)
 out=short_conv(x,state,w)
 print(dtype,'error',float((ref.to(dtype).float()-out.float()).abs().max()),'state match',bool(torch.equal(state,cat[:,:,-4:])),flush=True)
