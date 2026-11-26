import time,threading,torch
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
e=InklingEngine(LoadSettings(context_length=2048))
try:
 e.load()
 options={'temperature':0,'top_p':1,'max_tokens':32,'reasoning_effort':'none'}
 start=time.perf_counter()
 result=e.generate([{'role':'user','content':'Say hello.'}],options,lambda x:None,threading.Event())
 elapsed=time.perf_counter()-start
 print('generated',result['usage']['completion_tokens'],'tokens in',round(elapsed,2),'seconds',round(result['usage']['completion_tokens']/elapsed,2),'tokens/s',flush=True)
 # Check chunked prefill against a single prefill on a short prompt.
 ids=e.tokenizer.apply_chat_template([{'role':'user','content':'Explain the color of the sky in one sentence.'}],tokenize=True,return_dict=True,return_tensors='pt',reasoning_effort='none')['input_ids'].cuda()
 with torch.inference_mode():
  full=e.model(input_ids=ids,use_cache=True,logits_to_keep=1)
  first=e.model(input_ids=ids[:,:8],use_cache=True,logits_to_keep=1)
  split=e.model(input_ids=ids[:,8:],cache=first.past_key_values,use_cache=True,logits_to_keep=1)
  a,b=full.logits[:,-1],split.logits[:,-1]
  print('prefill logits max diff',float((a-b).abs().max()),'mean diff',float((a-b).abs().mean()),'top',int(a.argmax()),int(b.argmax()),flush=True)
finally:e.unload()
