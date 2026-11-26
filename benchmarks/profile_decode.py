import torch,time
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
e=InklingEngine(LoadSettings(context_length=2048))
try:
 e.load()
 t=e.tokenizer.apply_chat_template([{'role':'user','content':'Say hello.'}],return_tensors='pt',return_dict=True,tokenize=True,reasoning_effort='none')['input_ids'].cuda()
 with torch.inference_mode():
  out=e.model(input_ids=t,use_cache=True,logits_to_keep=1)
  c=out.past_key_values
  z=torch.argmax(out.logits[:,-1,:],dim=-1).view(1,1)
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
   o=e.model(input_ids=z,cache=c,use_cache=True,logits_to_keep=1)
   torch.cuda.synchronize()
  print(p.key_averages().table(sort_by='self_cpu_time_total',row_limit=25),flush=True)
  print(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=20),flush=True)
finally:e.unload()
