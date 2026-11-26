import time,threading,torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (Inkling2LoopRMSNorm,Inkling2LoopUnweightedRMSNorm,Inkling2LoopShortConvolution,Inkling2LoopBlockAttentionResidual,Inkling2LoopMessageAttentionResidual,Inkling2LoopMessageGate,Inkling2LoopExperts,Inkling2LoopL2Clip,Inkling2LoopScaledL2Clip,Inkling2LoopLogScaledL2Clip)
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
e=InklingEngine(LoadSettings(context_length=2048))
try:
 e.load()
 types=(Inkling2LoopRMSNorm,Inkling2LoopUnweightedRMSNorm,Inkling2LoopShortConvolution,Inkling2LoopBlockAttentionResidual,Inkling2LoopMessageAttentionResidual,Inkling2LoopMessageGate,Inkling2LoopExperts,Inkling2LoopL2Clip,Inkling2LoopScaledL2Clip,Inkling2LoopLogScaledL2Clip)
 modules=[m for m in e.model.modules() if isinstance(m,types)]
 optimized=[m.forward for m in modules]
 original=[type(m).forward.__get__(m,type(m)) for m in modules]
 def switch(methods):
  for m,f in zip(modules,methods):m.forward=f
 ids=e.tokenizer.apply_chat_template([{'role':'user','content':'Say hello.'}],tokenize=True,return_dict=True,return_tensors='pt',reasoning_effort='none')['input_ids'].cuda()
 with torch.inference_mode():
  switch(original);a=e.model(input_ids=ids,use_cache=True,logits_to_keep=1)
  switch(optimized);b=e.model(input_ids=ids,use_cache=True,logits_to_keep=1)
  for step in range(5):
   x,y=a.logits[0,-1].float(),b.logits[0,-1].float()
   p,q=torch.softmax(x,0),torch.softmax(y,0)
   print('step',step,'top',int(x.argmax()),int(y.argmax()),'TV',float((p-q).abs().sum()/2),'mean_logit_diff',float((x-y).abs().mean()),flush=True)
   token=x.argmax().view(1,1)
   switch(original);a=e.model(input_ids=token,cache=a.past_key_values,use_cache=True,logits_to_keep=1)
   switch(optimized);b=e.model(input_ids=token,cache=b.past_key_values,use_cache=True,logits_to_keep=1)
 options={'temperature':0,'top_p':1,'max_tokens':32,'reasoning_effort':'none'}
 for run in range(2):
  start=time.perf_counter()
  result=e.generate([{'role':'user','content':'Say hello.'}],options,lambda x:None,threading.Event())
  elapsed=time.perf_counter()-start
  print('optimized',run,'tokens',result['usage']['completion_tokens'],'time',round(elapsed,2),'t/s',round(result['usage']['completion_tokens']/elapsed,2),flush=True)
finally:e.unload()
