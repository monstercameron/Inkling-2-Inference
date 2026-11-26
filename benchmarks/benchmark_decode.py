import time, threading, torch
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
from inkling_server.experts import install_decode_dispatch
e=InklingEngine(LoadSettings(context_length=2048))
try:
 e.load()
 experts=[layer.mlp.experts for layer in e.model.model.layers]
 optimized=[x.forward for x in experts]
 original=[x.forward.__func__.__defaults__[0] for x in experts]
 options={'temperature':0,'top_p':1,'max_tokens':24,'reasoning_effort':'none'}
 for name,functions in [('reference',original),('batched',optimized)]:
  for expert,method in zip(experts,functions): expert.forward=method
  out=[]
  start=time.monotonic()
  result=e.generate([{'role':'user','content':'Say hello.'}],options,out.append,threading.Event())
  elapsed=time.monotonic()-start
  print(name,'seconds',round(elapsed,2),'tokens',result['usage']['completion_tokens'],'tok/s',round(result['usage']['completion_tokens']/elapsed,2),'text',repr(''.join(out)),flush=True)
finally: e.unload()
