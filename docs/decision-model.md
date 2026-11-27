# Local decision model

Inkling exposes the KnowLine-4B-Gen5.5 System 1 decision model through
`POST /v1/systemone` and the MCP tool `inkling_decide`. The model is independent
of the main chat model; it classifies or scores supplied options, it does not
execute tools or generate a chat answer. The model publisher's MIT-licensed
serving code and Apache-2.0 weights are downloaded outside the repository.

Install with `.venv\Scripts\python.exe -m tools.install_decision`. By default
the files live under `~/models/KnowLine-4B-Gen5.5`; set
`INKLING_DECISION_MODEL_PATH` before starting the server to choose another
location. The installer uses a pinned Hugging Face revision. CUDA and the
project's existing Python dependencies are required.

Call `POST /api/decision/load` to load and warm the model ahead of time, or let
the first decision load it on demand. `GET /api/decision/status` reports state,
and `POST /api/decision/unload` frees it. Requests are serialized to share one
resident GPU model. Loading uses about 9 GB for weights plus runtime memory.

Example request to `/v1/systemone` or as the MCP tool arguments:

```json
{
  "state": "My order arrived broken and I want a refund.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Where should this request go?",
      "criteria": {"refund": "Process a refund", "shipping": "Track a shipment"}
    }
  }
}
```

Questions can also use `noul` for a yes/no probability or `score` with an array
of ordered criteria. Results contain the model's option scores, not guarantees.
The official Gen5.5 read-twice layout is enabled. This native Windows backend
uses Transformers rather than the publisher's Linux SGLang/FP8 stack. Fused
gated-delta attention uses `flash-linear-attention` and `fla-core` from the
project requirements. Triton kernels compile on first use and cache locally;
call the load endpoint in advance to avoid that cost on the first request.
Convolution still uses the Transformers fallback. This backend supports text
only. The reported `inference_ms` excludes model loading and queue time.

## Small model evaluation

Run `.venv\Scripts\python.exe -m tools.eval_decision` to load the installed
model and evaluate hand-written routing, classification, yes/no, and ordinal
cases. It validates result shapes and probabilities, reports each prediction
and warm inference latency, and exits with a nonzero status if any case fails.
Warm-up time includes model loading and any kernel compilation. Median and p95
are calculated only for the small set of sequential evaluation requests; p95
uses the nearest-rank method. This is a smoke evaluation, not a leaderboard or
a representative measure of real-world decision quality.
