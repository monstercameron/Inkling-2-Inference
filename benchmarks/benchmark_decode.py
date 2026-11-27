import time
import threading
from inkling_server.settings import LoadSettings
from inkling_server.engine import InklingEngine

e = InklingEngine(LoadSettings(context_length=2048))
try:
    e.load()
    options = {"temperature": 0, "top_p": 1, "max_tokens": 32, "reasoning_effort": "none"}
    out = []
    start = time.monotonic()
    result = e.generate([{"role": "user", "content": "Say hello."}], options, out.append, threading.Event())
    elapsed = time.monotonic() - start
    print(
        "quantized", "seconds", round(elapsed, 2),
        "tokens", result["usage"]["completion_tokens"],
        "tok/s", round(result["usage"]["completion_tokens"] / elapsed, 2),
        "metrics", e.last_metrics,
        "text", repr("".join(out)),
        flush=True,
    )
finally:
    e.unload()
