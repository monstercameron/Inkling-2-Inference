# Inkling Studio

Inkling Studio runs Inkling 2 Mini locally on the NVIDIA RTX Spark N1X. It provides a chat interface, model controls and an OpenAI-compatible chat completions API.

## Start

Double-click `Start Inkling Studio.cmd`. It starts the server on `http://127.0.0.1:8297` if needed and opens the interface. The existing `Launch Inkling Studio.cmd` is an alias. Use **Load model** at the top of the app or in Settings. The loading bar shows weight-reading progress across the model and projector; initial preparation is indeterminate. Loading the model can take around a minute. Select **Unload** in Settings to stop an active request or cancel a load and free the model's GPU memory. Cancellation is checked between weight chunks and generation steps; actual release also depends on Windows and CUDA.

To start the server without opening a browser, run `& '.\Start Inkling Studio.cmd' --no-browser` in PowerShell from the project folder, or use `.\.venv\Scripts\python.exe launch.py --no-browser`. The launcher reuses a running Inkling server and reports a port conflict if another service is using port 8297. The model remains unloaded until you load it through the app or API.

After changing server code, double-click `Restart Inkling Studio.cmd` to unload the model and restart the server. The model stays unloaded after restart; select **Load model** when ready. Reload the browser page to pick up interface changes.

For a restart without opening a browser, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\restart.ps1 -NoBrowser` from the project folder.

The application reads the existing Q4_K_M model and vision projector from the LM Studio model folder. Their paths are editable in Settings. Generation settings and the context and memory limits can be changed while the server is running. Changing a model or projector path takes effect on the next model load. Settings are stored in `settings.json` and conversations are stored in the browser.

## Browser

Select **Browser** in the top bar and enter an HTTP(S) address. The page is displayed in the panel as an updating view of a separate, isolated Edge session. Click the page and type to interact; the **DOM** and **Console** tabs show the page markup and console messages, and the Console tab accepts JavaScript expressions. The session does not use your regular browser profile, and downloads are disabled. **End session** closes it.

To let the model browse, check **Allow model to use browser tools** in that panel and ask it to open or inspect a site. The model can navigate, read the DOM and console, click, fill inputs, scroll, and run JavaScript in the page. Tool calls and results appear in the conversation. Browser tools are off until enabled in the panel, and the model can affect the sites it visits. Page content and console output are untrusted data; check the model's actions and results. The panel uses a periodically refreshed screenshot rather than embedding the external site directly, so some interactions and rapidly changing content may not be reproduced perfectly.

## Context compaction

Automatic compaction is enabled by default. When a prompt approaches the configured context limit, the model summarizes older complete turns and keeps recent turns and system/developer instructions. It preserves tool-call exchanges as units and can summarize image-containing turns. The full saved browser conversation is not changed. A summary can omit or misstate details, and producing it takes additional inference time. The latest generation metrics report when compaction was used. Settings let you turn it off, change the threshold, and choose how many recent user turns to keep.

Compaction also applies to API requests. Optional request fields `context_compaction`, `compaction_threshold`, and `compaction_keep_turns` override the corresponding settings. If an individual turn or a complete summary cannot fit, the server reports an error instead of silently dropping history. The compaction mechanism has been tested with the model tokenizer and synthetic inference; summary quality with the full model has not yet been validated.

## API

The base URL is `http://127.0.0.1:8297/v1` and the model ID is `inkling-2-mini`. The server must have the model loaded before accepting completions.

```powershell
$body = @{
  model = 'inkling-2-mini'
  messages = @(@{ role = 'user'; content = 'Say hello.' })
  max_tokens = 256
  reasoning_effort = 'none'
} | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8297/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

`GET /v1/models` and `POST /v1/chat/completions` are available. Chat completions support streaming, temperature, top-p, output limits, reasoning effort and text or image input. Images can be passed as OpenAI-style `image_url` content parts containing a base64 data URL or an HTTP(S) URL. This is a local implementation of these endpoints, and additional OpenAI features are not yet implemented.

### Structured JSON

Select **JSON object** or **JSON schema** under Settings → Generation, or pass `response_format` to a chat completion. For example:

```json
{"type":"json_schema","json_schema":{"name":"answer","strict":true,"schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}}}
```

`{"type":"json_object"}` accepts any JSON object, and `{"type":"text"}` restores ordinary text. JSON generation masks tokens using the requested format and validates a completed response against the schema. The schema root must be an object; references are limited to local `#/$defs/` entries. Some advanced schema constraints are validated after generation rather than constrained during sampling, and unsupported schemas or invalid completed output produce an error. A response stopped by the token limit can be incomplete and reports `finish_reason: "length"`. The first structured request builds a tokenizer index and may take longer. JSON mode is tested with the actual tokenizer and synthetic model logits; full-model output still needs verification.

### Tool calls and client-provided skills

Pass OpenAI-style `tools` function definitions to `/v1/chat/completions`. A response may contain `message.tool_calls` and `finish_reason: "tool_calls"`; function arguments are JSON strings. The client executes the function, then sends another request with the assistant message and a `role: "tool"` result whose `tool_call_id` matches the call. The server does not execute tools or access the user's Codex tools or skills. Streamed responses return complete tool calls as `delta.tool_calls` chunks, followed by the `tool_calls` finish reason.

The server accepts `tool_choice` values `auto`, `none`, `required`, or a named function choice, and `parallel_tool_calls: false`. Required, named, and single-call choices are prompted and checked after generation; they are not enforced by constrained decoding. If the model stops without a required call or returns too many calls, inference reports an error. If it reaches the output limit first, the response can finish with `length`.

Skills are optional client-supplied instructions, not executable plugins. To supply them, add the Inkling Studio extension `"skills": [{"name": "concise", "instructions": "Keep answers brief."}]` to a request. Standard OpenAI-compatible clients can instead include skill instructions in a system or developer message; clients that support additional body fields can pass `skills` there. Each request must include any desired skills. No local skill directories are loaded automatically.

Example request body:

```json
{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
  }}],
  "skills": [{"name": "concise", "instructions": "Answer briefly."}],
  "tool_choice": "auto"
}
```

The local model's template and response parser follow the [Inkling 2 Mini tool-calling format](https://huggingface.co/blog/inkling2mini#tool-calling). Tool calling has been tested with the model's tokenizer and simulated server responses; full-model tool selection still needs validation.

Management endpoints are `GET /api/status`, `PUT /api/settings`, `POST /api/model/load` and `POST /api/model/unload`. The status response includes current GPU allocation, the dedicated memory budget, time to first token, decode throughput after the first token, and overall throughput including prefill. Completion token counts include reasoning tokens.

On Windows, Settings and `/api/status` also show available physical memory and commit headroom, including before loading. Commit headroom can include pagefile capacity; neither figure guarantees that a model load will remain responsive.

Browser endpoints include `GET /api/browser/tools`, `GET /api/browser/status`, `GET /api/browser/screenshot`, `POST /api/browser/action`, and `POST /api/browser/close`. A client may also provide the browser tool schemas in a chat completion and execute returned calls through the action endpoint. The browser panel does this loop when browser tools are enabled.

For terminal chat, run `.\.venv\Scripts\python.exe chat.py --load`. Use `--image C:\path\to\image.png` to attach an image to the first message. Type `/new` to clear the conversation or `/exit` to leave.

## Runtime

The project uses native Windows ARM64 CUDA PyTorch and Triton. The GGUF reader reads the existing quantized weights through bounded file buffers and expands them into GPU-resident BF16 tensors. A PyTorch model implementation supplies the architecture and caches. Custom Triton kernels handle GGUF dequantization, single-token expert execution, normalization, attention residuals and short convolutions. The server owns the generation loop and sampling.

The GPU budget defaults to 90% of the 96 GiB reported by `nvidia-smi`. A process-level PyTorch allocation limit is calculated from this dedicated budget. Windows and CUDA control actual memory residency. The expanded model and projector used about 49.3 GiB of PyTorch GPU allocations in a previous load. On this Windows system, later loads caused severe system-memory pressure and paging despite free GPU memory; one load had to be stopped. Free GPU capacity alone therefore does not establish that loading is safe alongside other workloads. Check available system memory and avoid loading while the machine is under pressure. Cancellation and driver cleanup may take time.

Text and image requests have worked in earlier tests, but numerical equivalence with the reference is not fully established: chunked prefill produced different logits in a limited comparison. The 1,048,576-token model context limit does not guarantee that a particular context fits in memory or runs quickly; the longest recorded test used 4,216 prompt tokens. Tune context length and budget for the workload.

## Recreate the environment

Use Windows ARM64 Python 3.12 with an NVIDIA driver and CUDA libraries compatible with NVIDIA's Windows ARM64 PyTorch build.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The small tokenizer, configuration and processor files in `assets` come from `thinkingmachines/Inkling-2-Mini`. Model weights and the projector stay in their existing folder. If startup fails, inspect `logs/server.log`; if port 8297 is occupied, stop the other service before trying again. Local settings, logs, environments, dependency installs, and model weights are excluded by `.gitignore`.

## Checks

From the project folder, run `.\.venv\Scripts\python.exe -m unittest tests.test_launcher tests.test_api tests.test_service_concurrency` for startup, API and lifecycle checks, and `.\.venv\Scripts\python.exe -m unittest tests.test_streamed_weights` to compare streamed dequantization against GGUF's reference implementation and check cancellation. Other checks under `tests` exercise model mapping, fused kernels, the vision encoder and actual generation. Full-model tests allocate tens of GiB on the GPU and can put heavy pressure on Windows memory.

To compare every streamed projector tensor with the original file and run an image through the vision encoder, run `.\.venv\Scripts\python.exe -m tests.verify_vision_weights`. This loads the projector on the GPU, but does not load the language model.

For a small-model diagnostic of chunked prefill, run `.\.venv\Scripts\python.exe -m tests.verify_small_prefill`. It uses random weights and reports numerical differences; it is not a full-checkpoint equivalence test.

For an isolated comparison of experimental compact and expanded experts using sampled checkpoint weights, run `.\.venv\Scripts\python.exe -m benchmarks.benchmark_compact_experts`. Its memory and timing results cover only the sampled experts, not end-to-end inference.

`.\.venv\Scripts\python.exe -m benchmarks.estimate_weight_storage` estimates weight payloads from GGUF metadata without loading the model. `.\.venv\Scripts\python.exe -m benchmarks.probe_compact_layer_memory` copies one layer's compact experts to CUDA while monitoring Windows memory. Neither command tests a full compact model; the probe checks cancellation between chunks and stops if available Windows physical memory falls below 10 GiB.

`.\.venv\Scripts\python.exe -m tests.verify_compact_layer` compares compact and expanded expert decoding, 16-token prefill, and routing by the actual layer-0 router. It loads one packed tensor pair on the GPU and is not a full-model test.

Run `.\.venv\Scripts\python.exe -m unittest tests.test_browser tests.test_compaction` for browser and compaction checks. The browser tests use the installed Microsoft Edge. For UI tests, install Node.js dependencies with `npm install` and run `npm run test:ui`; the optional `node tests/test_browser_live.cjs` also checks the browser panel against a running local server and closes its browser session afterward.
