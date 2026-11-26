import time,torch
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
e=InklingEngine(LoadSettings(context_length=2048))
try:
 e.load()
 ids=e.tokenizer.apply_chat_template([{'role':'user','content':'Explain why the sky is blue in one sentence.'}],tokenize=True,return_dict=True,return_tensors='pt',reasoning_effort='none')['input_ids'].cuda()
 with torch.inference_mode():
  start=time.perf_counter()
  full=e.model(input_ids=ids,use_cache=True,logits_to_keep=1)
  first=e.model(input_ids=ids[:,:8],use_cache=True,logits_to_keep=1)
  split=e.model(input_ids=ids[:,8:],cache=first.past_key_values,use_cache=True,logits_to_keep=1)
  for step in range(5):
   a,b=full.logits[0,-1].float(),split.logits[0,-1].float()
   p,q=torch.softmax(a,0),torch.softmax(b,0)
   print('step',step,'logit mean diff',float((a-b).abs().mean()),'top tokens',int(a.argmax()),int(b.argmax()),'prob maxdiff',float((p-q).abs().max()),'TV',float((p-q).abs().sum()/2),flush=True)
   token=a.argmax().reshape(1,1)
   full=e.model(input_ids=token,cache=full.past_key_values,use_cache=True,logits_to_keep=1)
   split=e.model(input_ids=token,cache=split.past_key_values,use_cache=True,logits_to_keep=1)
  print('elapsed',round(time.perf_counter()-start,2),flush=True)
finally:e.unload()
