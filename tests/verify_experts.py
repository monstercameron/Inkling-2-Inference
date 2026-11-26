import types, time, torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts
from transformers import Inkling2LoopTextConfig
from inkling_server.experts import install_decode_dispatch
config=Inkling2LoopTextConfig(hidden_size=64,moe_intermediate_size=32,n_routed_experts=8,num_experts_per_tok=4)
module=Inkling2LoopExperts(config).to(device="cuda",dtype=torch.bfloat16)
torch.manual_seed(23)
with torch.no_grad():
 module.gate_up_proj.normal_(0,.04);module.down_proj.normal_(0,.04)
x=torch.randn(1,64,device="cuda",dtype=torch.bfloat16)
i=torch.tensor([[7,0,4,3]],device="cuda")
w=torch.tensor([[.1,.2,.3,.4]],device="cuda")
with torch.inference_mode():
 expected=module(x,i,w)
 fake=types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(experts=module))]))
 install_decode_dispatch(fake)
 got=module(x,i,w)
 print("max error",float((expected.float()-got.float()).abs().max()),"passed",bool(torch.allclose(expected.float(),got.float(),atol=.001,rtol=.02)))
