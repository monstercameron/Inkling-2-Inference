import time,threading,torch
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
e=InklingEngine(LoadSettings(context_length=2048))
try:
 e.load()
 options={'temperature':0,'top_p':1,'max_tokens':32,'reasoning_effort':'none'}
 for i in range(2):
  start=time.perf_counter()
  result=e.generate([{'role':'user','content':'Say hello.'}],options,lambda x:None,threading.Event())
  elapsed=time.perf_counter()-start
  print('run',i,'tokens',result['usage']['completion_tokens'],'time',round(elapsed,2),'tok/s',round(result['usage']['completion_tokens']/elapsed,2),flush=True)
finally:e.unload()
