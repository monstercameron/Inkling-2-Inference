import time
import torch
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine
e=InklingEngine(LoadSettings(context_length=2048))
start=time.monotonic()
try:
    e.load()
    print('LOADED',round(time.monotonic()-start,2),'allocated GiB',round(torch.cuda.memory_allocated()/2**30,2), flush=True)
    import threading
    def emit(s): print(s, end='', flush=True)
    result=e.generate([{'role':'user','content':'Write a friendly short greeting.'}], {'temperature':0,'top_p':1,'max_tokens':128,'reasoning_effort':'none'},emit,threading.Event())
    print('\nRESULT',result,flush=True)
finally:
    e.unload()
    print('UNLOADED',round(torch.cuda.memory_allocated()/2**30,2), flush=True)
