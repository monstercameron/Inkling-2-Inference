# Inkling Studio dev log

## 2026-11-28 — DFlash 2 Block-Diffusion Speculative Decoding, Blackwell Small-M Verify Kernels & Model Settings Controls (v1.19.0–v1.20.0)

### Summary

Implemented a native Triton + CUDA-Graph **DFlash 2 block-diffusion speculative decoding engine** (`inkling_server/dflash2.py`) alongside Blackwell SM121 small-M verify kernels, doubled sliding-window KV rings, single-launch flat convolution commits, and opt-in MoE expert tail-skipping (`off` / `turbo` / `turbo-max`). Exposed DFlash 2 speculative decoding, custom drafter path override, and Turbo mode directly in **Settings → Model** (applying live when the model is awake).

### Where to get the DFlash 2 drafter

Download the Apache-2.0 DFlash 2 drafter weights from Hugging Face:

- **Repository:** `https://huggingface.co/incoai/Inkling-2-Mini-DFlash2`
- **Files needed (~990 MB total):** `config.json` and `model.safetensors`
- **Quick install (auto-detected automatically):** place both files in `~/models/Inkling-2-Mini-DFlash2` (or in an `Inkling-2-Mini-DFlash2` folder directly next to your `Inkling-2-Mini` checkpoint):
  ```powershell
  hf download incoai/Inkling-2-Mini-DFlash2 --local-dir "$HOME/models/Inkling-2-Mini-DFlash2"
  ```
- **Custom path or toggle:** open **Settings → Model** to toggle **DFlash 2 speculative decoding** on/off, point **DFlash 2 drafter folder** at any custom directory, or switch **Expert tail-skipping (Turbo)** between **Off (Exact)**, **Turbo**, and **Turbo Max**. Environment overrides (`INKLING_DFLASH2=0`, `INKLING_DFLASH2_PATH=...`, `INKLING_TURBO=turbo|turbo-max`) also continue to work.
- If the drafter weights are not installed, Inkling Studio automatically falls back to standard exact CUDA-Graphed M=1 decoding with zero errors.

### Benchmarks (RTX Spark N1X 96 GiB, SM 12.1, NVFP4)

| Workload | Exact Baseline (M=1) | DFlash 2 Exact (`turbo=off`) | DFlash 2 + `turbo-max` |
|---|---:|---:|---:|
| Code (Quicksort) | 34.8 tok/s | **59.48 tok/s** (1.71×, 3.88 tok/step) | **80.16 tok/s** (2.31×, 4.57 tok/step) |
| Math (Sum of squares) | 34.9 tok/s | **73.32 tok/s** (2.10×, 4.79 tok/step) | **101.64 tok/s** (2.91×, 5.64 tok/step) |
| Chat / Creative | 34.5 tok/s | **45.15 tok/s** (1.31×, 2.66 tok/step) | **45.15 tok/s** (1.31×, 2.66 tok/step) |
| Counting / Repetitive | 38.8 tok/s | **134.16 tok/s** (3.46×, 7.32 tok/step) | **107.29 tok/s** (2.77×, 5.96 tok/step) |

Live end-to-end `InklingEngine` streaming verification:
- Greedy (`T=0`): **76.07 tok/s** (mean 4.91 accepted tokens/step, 100% bit-exact to greedy baseline).
- Stochastic (`T=0.7, top_p=0.95`): **66.34 tok/s** (mean 4.69 accepted tokens/step, lossless rejection sampling).

### Key Technical Changes

- **DFlash 2 Drafter (`inkling_server/dflash2.py`):** 5-layer bidirectional sliding-window (`2048`) drafter conditioned on target hidden taps `[5, 23, 41, 48]`, 2-tap group-16 dynamic causal conv Triton kernel, per-tensor FP8 E4M3 fast path via `torch._scaled_mm` for draft linear layers + screening `lm_head`, CUDA-Graphed Split-KV ring-attention draft (`~4.7 ms`, shared by greedy and stochastic modes) + step ingest (`~0.55 ms`), and fused greedy bilinear rank-256 candidate selector.
- **Blackwell Small-M Verify Kernels (`inkling_server/quantization.py`, `inkling_server/attention.py`, `inkling_server/cuda_graph.py`, `inkling_server/convolution.py`):**
  - Lowered grouped `tl.dot_scaled` threshold from `16 → 4` with `BM=32, BN=64` small-M config and tight `max_tiles` (33% faster `M=8` NVFP4 MoE).
  - Added CUDA-Graph-safe `verify_attention_gated_static` (GQA-3 Tensor-Core Split-KV sharing K/V loads across 24 query rows = 3 heads × 8 tokens; matches M=1 decode within 1 BF16 ULP).
  - Doubled SWA ring capacity (`2048` for `W=1024`) so rejected speculative slots never overwrite live tokens (zero KV rollback) and packed all 192 short-conv states into one contiguous tensor for 1-kernel `commit_verify` (`4.5 ms → 0.3 ms`).
- **Opt-In Expert Tail-Skipping & Settings UI (`inkling_server/loop_opt.py`, `inkling_server/settings.py`, `inkling_server/engine.py`, `frontend/view/settings.go`, `internal/domain/types.go`, `internal/l10n/locales/*.json`):**
  - Added `speculative_decoding`, `draft_model_path`, and `turbo_mode` (`off` / `turbo` / `turbo-max`) to `LoadSettings` and the **Settings → Model** panel across all 5 locales (`en`, `es`, `de`, `ja`, `ar`), with live GPU recapture/toggle support in `InklingEngine.update_settings`.

## 2026-11-27 (Part 6) — Android phone client status

### Available on home Wi-Fi

Inkling Remote serves the Chrome home-screen chat over HTTPS on port `8444`. The user confirmed that chat opened on their Android phone. The signed-in page now supports typed messages, **Microphone** for an editable draft, and **Wake word** for hands-free submission while the chat is open. Sign-in uses an eight-digit code. When the laptop’s Wi-Fi address changed, the old link timed out. Starting **Start Inkling Mobile LAN.cmd** printed the new address, where HTTPS sign-in and the chat controls were verified.

### Voice fixes and verification

- Saving generation settings previously reset the speech recognizer’s model path. Settings saves now preserve the voice and search configuration.
- The phone could recognize “Computer” and lose the question immediately afterward when it switched audio streams. It now captures both parts on the same wake stream and keeps listening while the reply appears.
- A Pixel 7–emulated Chromium session fed recorded speech through the microphone on the live LAN page. Manual dictation filled the draft. In wake mode, “Computer, what is two plus two?” submitted the question and the laptop replied “Two plus two is four.” Wake listening stayed armed after the reply.

### Remaining gaps

- The phone has its own chat page and shares Studio’s voice controller. Studio features such as thread management, model settings, and tool panels still require separate phone integration. A shared responsive chat interface is the proposed next step.
- Microphone permissions, wake capture, and home-screen installation still need a physical Android Chrome test. The handset confirmation covered opening chat.
- The VPS deployment is prepared locally. Public DNS and the SSH tunnel have not been activated for phone access. Cellular access remains unverified.

## 2026-11-27 (Part 5) — End-to-End Frontend WASM, Domain DSP, Voice/Wake, Browser & Host Latency Optimization

### Summary

Completed the remaining cross-stack latency sweep from browser GWC WebAssembly down through pure-Go domain DSP/Markdown parsing, Go desktop/web hosts, and Python voice/wake/browser/engine modules, and rebuilt all Go binaries (`app.wasm`, `inkling-web.exe`, `InklingStudio.exe`).

### What Changed

- **Frontend GWC WASM (`frontend/chat_service.go`, `frontend/main.go`, `frontend/dom.go`, `frontend/voice.go`):**
  - Cached static backend tool catalogs (`/api/{browser,fs,notify,applets,memory,voice,search}/tools`) after first fetch so subsequent chat turns incur **zero** pre-send tool-schema HTTP round-trips (only dynamic `/api/mcp/tools` is re-fetched when MCP is enabled).
  - Lowered streaming UI frame throttle from `60 ms` to **`16 ms`** (~60 fps), replaced O(N²) `+=` token string concatenation with `strings.Builder`, replaced SSE `strings.Split` + `buf.Reset()` with zero-split `strings.Cut`, and parallelized multi-tool rounds for independent read/remote tools (`search`, `fs`, `mcp`, `memory`, `applets`).
  - Gated Settings `dirty` JSON marshaling (`3× json.Marshal` per render) behind `settingsOpen.Get()` so closed Settings never runs JSON marshaling on streamed token frames; scoped the `effort-select` DOM sync effect to effort/view changes; lowered model auto-load poll (`450 ms → 150 ms`) and TTS 503 retry (`300 ms → 150 ms`); hoisted `speechStripReplacer`.
- **Pure-Go Domain Hot Paths (`internal/domain/markdown.go`, `internal/domain/voice.go`):**
  - Added plain-text fast path + slice-based scanning to `ParseInline` (zero `strings.Builder` or byte-by-byte writes) and zero-allocation byte scanning to `isHorizontalRule`.
  - Made `ExtractSpeakableSentences` O(delta) by tracking code-fence parity incrementally instead of rescanning `strings.Count(fullText[:pos], "```")` per sentence.
  - Replaced per-frame heap slice allocations in `WakeGate.handleFrame()` with a fixed-size `[WakeMaxPrerollFrames][WakeFrameSamples]int16` ring buffer (**zero heap allocations/sec** while idle wake-listening in WASM).
- **Python Voice, Wake, Browser & Engine (`inkling_server/voice.py`, `inkling_server/wake.py`, `inkling_server/browser.py`, `inkling_server/engine.py`):**
  - Reused the persistent loopback `httpx.AsyncClient` pool for Qwen3-TTS, cached Kokoro voice lists on load, replaced `soundfile.info()` WAV inspection on MagpieTTS with O(1) 44-byte `struct.unpack_from` RIFF/WAVE header parsing, and lowered subprocess startup readiness polls (`250–300 ms → 60–80 ms`).
  - Eliminated per-frame `np.concatenate` in `SileroVadStream._score_frame()` using a preallocated contiguous FP32 input buffer and cached compiled wake-word regexes via `@lru_cache`.
  - Capped Playwright `networkidle` wait in `BrowserSession._settle()` at `600 ms` (down from `1800 ms`, avoiding full timeouts on persistent-connection SPAs) and cached `nvidia-smi` dedicated VRAM discovery in `engine.py` so `update_settings()` never spawns a subprocess.
- **Go Hosts (`internal/backend/supervisor.go`, `cmd/desktop/main.go`):**
  - Reduced backend startup readiness poll (`250 ms → 100 ms`) and skipped redundant Win32 system-tray menu redraws when status label and tooltip are unchanged.

### Verification

- `go run ./tools/build -target all`: rebuilt `gwc_assets/dist/app.wasm`, `bin/inkling-web.exe`, and `bin/InklingStudio.exe`.
- `go vet ./internal/... ./cmd/... ./tools/...` & Go unit tests (`domain`, `backend`, `webhost`, `l10n`, `frontend/view`): all passed.
- `go run ./cmd/desktop --smoke-test`: passed (`ok: true`, `tray_active: true`, `backend_up: true`).
- Python backend tests (all 14 `unittest` modules): **60/60 passed**.
- Go Playwright E2E UI suite (`./internal/e2e/...`): all passed (including `TestRedesignSettingsDialogStableSize`).

## 2026-11-27 (Part 4) — Service Layer, ASGI & Go Reverse-Proxy Latency Optimization

### Summary

Removed the remaining transport, event-loop, middleware, and disk-polling bottlenecks across both the Python FastAPI/service layer and the Go reverse proxy:
- **SSE streaming through ASGI (200-token burst):** `58.21 ms` (`0.291 ms/tok`) → **`1.625 ms` (`0.0081 ms/tok`)** (**35.8x faster**; first-token latency `58.10 ms` → **`1.556 ms`**).
- **Non-streaming `/v1/chat/completions` (200 tokens):** `21.51 ms` → **`0.638 ms`** (**33.7x faster**).
- **`GET /api/status`:** `2.423 ms` → **`0.511 ms`** (**4.7x faster**; `voice_manager.status()` dropped from `2.586 ms` → **`0.006 ms`**, **431x faster**).
- **Go reverse-proxy SSE buffering (`internal/backend/supervisor.go`):** eliminated the artificial `40 ms` `FlushInterval` stall (`FlushInterval = -1` flushes every SSE chunk immediately, verified `<25 ms` in `TestProxyHandlerFlushesSSEImmediately`).

### Benchmarks (ASGI & Service Layer)

| Operation | Before | After | Speedup |
|---|---|---|---|
| `voice_manager.status()` | 2.586 ms | **0.006 ms** | **431x** |
| `_with_capabilities()` | 2.021 ms | **0.012 ms** | **168x** |
| `search_manager.status()` | 0.138 ms | **0.002 ms** | **69x** |
| `decision.status()` | 0.040 ms | **0.001 ms** | **40x** |
| `HTTP GET /api/status` | 2.423 ms | **0.511 ms** | **4.7x** |
| `ModelService.stream()` (200-tok burst) | 50.980 ms | **0.387 ms** | **131.7x** |
| `ModelService.complete()` (200-tok non-stream) | 50.980 ms | **0.196 ms** | **260x** |
| `POST /v1/chat/completions` SSE (200 tok) | 58.213 ms (0.291 ms/tok) | **1.625 ms (0.0081 ms/tok)** | **35.8x** |
| `POST /v1/chat/completions` non-stream (200 tok) | 21.511 ms | **0.638 ms** | **33.7x** |
| Go reverse-proxy SSE flush delay | up to 40.0 ms/chunk | **0 ms (`FlushInterval = -1`)** | Instant |

### What Changed

- **`inkling_server/service.py`:**
  - Added `@dataclass(slots=True)` on `StreamEvent` and a dedicated single-thread `ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-gpu")` so CUDA inference never queues behind file/search/memory threads and keeps CUDA thread-local state pinned to one thread.
  - Replaced per-token `asyncio.Queue` + `loop.call_soon_threadsafe` wakeups in `ModelService.stream()` with a coalesced `deque` + lazy `asyncio.Future` bridge (1 kernel wakeup per burst, zero delay on single tokens).
  - Added `ModelService.complete()` for non-streaming completions with zero cross-thread event-loop wakeups or `StreamEvent` allocations.
- **`inkling_server/app.py`:**
  - Replaced `@app.middleware("http")` (Starlette `BaseHTTPMiddleware`, which spawns an `anyio` task group + memory stream channel on every request and every SSE chunk) with a pure zero-overhead ASGI middleware (`_OpenAICorsAndCacheMiddleware`).
  - Pre-encoded SSE framing prefixes to UTF-8 `bytes` directly and added `X-Accel-Buffering: no`; routed non-streaming chat through `service.complete()`; skipped redundant `validate_format()` on default `"text"` mode, double JSON roundtrips on `/api/browser/action` & `/api/mcp/call`, and double `DecisionRequest` validation on `/v1/systemone`.
- **Sub-service caching & pooling (`voice.py`, `wake.py`, `decision.py`, `web_search.py`, `mcp_client.py`, `memory.py`):**
  - Added 10 s TTL asset probe caching in `VoiceManager` (eliminating 4× recursive `rglob()` walks on every `/api/status` poll) and `DecisionService`; cached `find_silero_vad_onnx()` in `wake.py`, `_ddgs_installed()` in `web_search.py`, `status()` in `McpManager`, and `format_summary()` in `MemoryStore`.
  - Added a persistent keep-alive `httpx.Client` pool in `SearchManager` (reusing TCP+TLS across searches/fetches) and concurrent `asyncio.gather` server startup/shutdown in `McpManager.sync()`.
- **Go reverse proxy & supervisor (`internal/backend/supervisor.go`):**
  - Set `proxy.FlushInterval = -1` (immediate SSE flush instead of 40 ms buffering), configured a pooled low-latency `http.Transport` (`MaxIdleConnsPerHost: 64`, `DisableCompression: true`), reused the pooled transport in `postJSON()`, cached `LANIPs()` for 30 s, and passed `--no-access-log` to `uvicorn`.

### Verification

- Go: `go vet ./internal/backend/... ./internal/webhost/...` and `go test -v ./internal/backend/... ./internal/webhost/...` (including new `TestProxyHandlerFlushesSSEImmediately`).
- Python: all 14 `unittest` modules (`60 tests`, including new `test_complete_and_coalesced_stream_burst_order`).

## 2026-11-27 (Part 3) — Python Runtime & Serving Latency Optimization

### Summary

Eliminated Python host overhead, sampling stalls, mid-request CUDA Graph recaptures, and O(N²) streaming decoding around the model so end-to-end `InklingEngine.generate()` now runs at **95–97% of raw CUDA Graph replay speed** (`25.63–25.66 ms/tok` vs `24.96 ms/tok` pure `graph.replay()`, i.e. **~0.67 ms/tok total Python + sampling + BPE + emit overhead**), with **`temp=0.8, top_p=0.9` matching greedy decode speed** (**38.97 tok/s** vs **39.02 tok/s**).

### Benchmarks (Real Inkling 2 Mini Checkpoint)

| Hot-path Stage | Before | After | Improvement |
|---|---|---|---|
| Cold `apply_chat_template` (1st request) | 39–51 ms | **0.79 ms** (short) / **8.68 ms** (4K) | **~50x** (warmed at `load()`) |
| `StaticDecodeRunner.prepare()` (>4K prompt) | 228–522 ms recapture + 12–46 ms copies | **0 ms recapture** + **6.77 ms** warm batched copy | **35–75x** (pre-captured 32K + excluded from TTFT) |
| Sampling `temp=0` (200K vocab) | 1.24 ms/tok | **0.079 ms/tok** (2-stage Triton argmax) | **15.7x** |
| Sampling `temp=1, top_p=1` (200K vocab) | 3.13 ms/tok | **0.199 ms/tok** (single-pass Triton Gumbel-Max) | **15.7x** |
| Sampling `temp=0.8, top_p=0.9` (200K vocab) | 5.06 ms/tok (`torch.sort`) | **0.236 ms/tok** (exact 4-stage Triton nucleus) | **21.4x** |
| Streaming BPE decode (1,500 tokens) | 257 ms O(N²) + space-wait lag (`21–85` emits/300 tok) | **3.19 ms** O(1) (`0.0021 ms/tok`, `295` emits/300 tok) | **80.6x** + instant token-by-token streaming |
| End-to-end `generate()` decode (`temp=0`) | ~35–38 tok/s | **39.02 tok/s** (`25.63 ms/tok` vs `24.96 ms` graph) | **97.4%** of raw graph speed |
| End-to-end `generate()` decode (`temp=0.8, top_p=0.9`) | ~27–30 tok/s (+10 ms/tok vs greedy) | **38.97 tok/s** (`25.66 ms/tok`) | **Zero top-p regression** |

### What Changed

- **Zero-allocation Triton GPU sampling (`inkling_server/sampling.py`):**
  - `FastTokenSampler`: reusable GPU scratch buffers + pinned scalar D2H readout. Uses 2-stage Triton `argmax` (`temp == 0`), single-pass fused Triton Gumbel-Max (`temp > 0, top_p >= 1.0`), and a 100% exact 4-stage Triton nucleus sampler (`_logsumexp_stage1/2` → block-pruned `_topp_filter_kernel` → single-block uint64 `tl.sort` `_topp_sample_kernel`) with exact `torch.sort` fallback only for ultra-flat distributions.
- **O(1) incremental streaming decoder (`inkling_server/sampling.py`):**
  - `IncrementalTokenDecoder` decodes only newly arrived tokens (holding back only incomplete trailing UTF-8 `U+FFFD` bytes and minimal stop-string suffix prefixes), replacing O(N²) full-history `tokenizer.decode()` and removing artificial space-wait buffering.
- **Batched cache seeding, packed step args & 32K pre-capture (`inkling_server/cuda_graph.py`):**
  - `StaticDecodeCache.load_from_dynamic()` batches KV and conv copies via `torch._foreach_copy_` / `torch._foreach_zero_` instead of ~288 individual `.copy_()` launches.
  - `StaticDecodeRunner` packs `(token_id, pos)` into a single 16-byte pinned H2D transfer per step and pre-captures up to 32K context during `warmup()` when ≥8 GiB VRAM is free.
- **1-step async GPU/CPU decode pipelining & warmup (`inkling_server/engine.py`):**
  - Samples and emits Token 0 before calling `prepare()` so cache seeding is excluded from TTFT; on tokens 2+, enqueues `StaticDecodeRunner.step()` *before* CPU BPE decoding and callback emission to overlap Python work 100% with GPU forward execution.
  - Caches special token IDs once at `load()`, removes redundant per-token `torch.tensor([[token]], device="cuda")` allocation on the CUDA-graph path, and warms Triton sampling kernels + Jinja chat template compilation during `load()`.
- **Service & FastAPI SSE overhead (`inkling_server/service.py`, `inkling_server/app.py`):**
  - Caches `inspect.signature(engine.generate)` reasoning capability per engine instance; adds a 30 s TTL cache to `_lan_ipv4_addresses()` on `/api/status`; pre-builds static SSE JSON prefixes in `/v1/chat/completions` streaming to avoid per-token dict reconstruction.

### Verification

- `unittest` across all 14 Python test modules (`59 tests`, including new `tests/test_sampling_and_streaming.py`): **59/59 passed**.

## 2026-11-27 (Part 2) — Native W4A4/W8A8 Blackwell `tl.dot_scaled`, GQA Split-KV Decode, and Zero-Copy Loop Fusion

### Summary

Continued kernel optimization pushed synthetic 8K prefill from **2,113–2,233 tok/s to 4,045–4,135 tok/s** (**4.3x** faster than the original 947 tok/s baseline), and **real Inkling 2 Mini checkpoint** prefill on a ~7,695-token prompt from the **617 tok/s** baseline to **3,723 tok/s** (**6.03x** faster, with zero first-prompt JIT stall). Real-checkpoint 16,499-token needle-in-a-haystack prefill runs at **3,221 tok/s** (21.2 GiB peak VRAM) and retrieves the needle accurately. CUDA-Graph decode throughput improved from **34.8 / 31.0 / 24.9 tok/s** to **40.0–44.2 / 44.2 / 38.1 tok/s** (synthetic at 128 / 8K / 32K context) and holds **32.7–38.0 tok/s** on the real checkpoint from 33 tokens all the way to 21K context.

### Hardware & Checkpoint Characterization (RTX Spark N1X / GB10, SM 12.1)

- **Compute & bandwidth:** 48 SMs, 24 MB L2, 96 GiB dedicated / 110.5 GiB CUDA addressable unified memory; measured HBM read bandwidth **261.7 GB/s** (`lm_head` BF16 GEMV) and **241.1 GB/s** (attention GEMV); cuBLAS BF16 dense GEMM **52.5 TFLOPS**.
- **Native `tl.dot_scaled` on SM 12.1 (Triton 3.8.0):**
  - NVFP4 (`e2m1` + `e4m3`, `128x128x256`): **164.3 TFLOPS** (**3.13x** BF16).
  - MXFP8 (`e4m3` + `ue8m0`, `64x128x128`): **87.7 TFLOPS** (**1.67x** BF16, `0.00e+00` error vs FP32 dequantized reference).
- **Real checkpoint check (`hf_quant_config.json` & safetensors):**
  - Layers 0–19 (40 expert tensors): NVFP4 with `required_activation_quantization` = `fouroversix_mae`, block size 16, per-token amax, E4M3 scales.
  - Layers 20–23 (8 expert tensors): MXFP8 with `required_activation_quantization` = `mxfp8_e4m3`, block size 32, UE8M0 scales.
  - MTP weights: **0 MTP keys** in the Mini safetensors (speculative MTP head is not shipped in this checkpoint).

### Benchmarks

#### Real Inkling 2 Mini Checkpoint (`InklingEngine`, `prefill_chunk = 4096`)

| Case | Prompt Tokens | Prefill Speed | Decode Speed | Peak VRAM | Notes |
|---|---|---|---|---|---|
| Previous real baseline (`/api/status`) | 7,681 | 617 tok/s | — | — | Before Parts 1 & 2 |
| **1st-call after load (7.7K Needle)** | 7,695 | **3,723 tok/s** (2.07 s) | **32.7 tok/s** | 20.36 GiB | **6.03x** vs baseline; zero JIT stall |
| **Warm 7.5K Needle** | 7,509 | **3,753 tok/s** (2.00 s) | **34.1 tok/s** | 20.36 GiB | Extracted `COBALT-7491-ZETA` |
| **16K Needle** | 16,499 | **3,221 tok/s** (5.12 s) | **33.3 tok/s** | 21.21 GiB | Extracted `COBALT-7491-ZETA` |
| **21K Prompt** | 21,147 | **2,868 tok/s** (7.37 s) | **33.9 tok/s** | 21.34 GiB | — |
| **Short Factual** | 33 | 178 tok/s | **38.0 tok/s** | 18.62 GiB | `Tokyo; 391` |

#### Synthetic Full-Size Prefill (8,192 tokens, idle GPU)

| Stage | Chunk 1024 | Chunk 4096 | Chunk 8192 |
|---|---|---|---|
| Original code (Part 1 baseline) | 947 tok/s | — | — |
| End of Part 1 (W4A16 grouped + fused ops) | 2,113 tok/s | 2,233 tok/s | 1,937 tok/s |
| **Part 2 (W4A4/W8A8 `dot_scaled` + zero-copy loop/conv/attn/gate)** | **3,372 tok/s** | **4,045 tok/s** | **4,135 tok/s** |

Component breakdown at 8,192 tokens, chunk 4096 (total **3,668 ms → 2,025 ms**):

| Component | End of Part 1 | End of Part 2 | Speedup |
|---|---|---|---|
| `experts_nvfp4` (44 passes × 2 chunks) | 1,445 ms | **572 ms** | **2.53x** |
| `sliding_attn` | 714 ms | **565 ms** | **1.26x** |
| `msg_gate` | 365 ms | **215 ms** | **1.70x** |
| `full_attn` | 328 ms | **184 ms** | **1.78x** |
| `static_sconv` | 220 ms | **66 ms** | **3.33x** |
| `experts_mxfp8` (4 passes × 2 chunks) | 176 ms | **109 ms** | **1.61x** |
| `dyn_sconv` (full-attn K/V dynamic conv) | 101 ms | **5.5 ms** | **18.4x** |
| `rms_norm` (fused into `out_dtype=bf16`) | 101 ms | **0.4 ms** | **250x** |

#### Synthetic Full-Size CUDA-Graph Decode (ms/tok & tok/s)

| Context | End of Part 1 | End of Part 2 | Speedup |
|---|---|---|---|
| 128 | 28.71 ms (34.8 tok/s) | **20.9 ms CUDA / 22.7–25.0 ms (40.0–44.2 tok/s)** | **1.15–1.27x** |
| 8,192 | 32.31 ms (31.0 tok/s) | **22.65 ms (44.2 tok/s)** | **1.43x** |
| 16,384 (CUDA profile) | 56.20 ms (17.8 tok/s) | **23.71 ms (42.2 tok/s)** | **2.37x** |
| 32,768 | 40.11 ms (24.9 tok/s) | **26.22 ms (38.1 tok/s)** | **1.53x** |

At `ctx=128`, **13.88 ms (66.5%)** of the 20.88 ms decode CUDA time is now cuBLAS BF16 dense GEMVs (`10.32 ms` attention projections + `3.56 ms` `lm_head`) running at 241–262 GB/s (hardware bandwidth roof).

### Changes

- **`inkling_server/quantization.py` — Native W4A4/W8A8 `tl.dot_scaled` MoE prefill, GPU counting-sort routing, and HW-dequant decode:**
  - Replaced W4A16/W8A16 grouped prefill with native Blackwell block-scaled MMA (`tl.dot_scaled`) matching `hf_quant_config.json`:
    - Per-token NVFP4 activation quantizer (`_quantize_nvfp4_tokens_kernel`) using hardware `cvt.rn.satfinite.e2m1x2.f32`, official `amax / 1536` global scale, and `fouroversix_mae` block selection (also updated `quantize_nvfp4_activations` from `6×448` to `1536`).
    - Single-accumulator grouped GEMMs (`_nvfp4_grouped_dot_scaled_kernel` with `BK=256/128`, `_mxfp8_grouped_dot_scaled_kernel`) plus single-pass fused SoftcappedSwiGLU+quantize (`_swiglu_quant_nvfp4_kernel`, `_swiglu_quant_mxfp8_kernel`) — half the accumulator registers of fused gate+up, giving **2.80x** on NVFP4 (17.87 → 6.38 ms/layer at T=4096) and **1.96x** on MXFP8 (26.43 → 13.45 ms/layer at T=4096).
  - Replaced `torch.argsort(flat, stable=True)` in `_routing_tiles` (which took **0.72–0.91 ms/layer**) with a 3-kernel GPU counting sort (`_routing_count_kernel` + single-CTA `_routing_prefix_kernel` + `_routing_scatter_kernel`), cutting routing overhead by ~20x while keeping deterministic slot-order combination. Also removed the power-of-two expert count restriction via `E_PAD = next_power_of_2(E)`.
  - Upgraded M=1 decode NVFP4 kernels (`_nvfp4_gate_up_batched_kernel`, `_nvfp4_down_reduce_batched_kernel`) from software integer `_e2m1_decode` to hardware `cvt.rn.f16x2.e2m1x2` + `mul.rn.f16x2` (`BLOCK_N=8, num_warps=4`), dropping 44-layer decode NVFP4 MoE from **7.50 ms → 2.93 ms** (`0.00e+00` diff vs reference).
- **`inkling_server/attention.py` & `inkling_server/cuda_graph.py` — Split-loop `exp2` prefill & GQA-3 Split-KV decode:**
  - **Decode:** Added zero-spill 3-head GQA + Split-KV decode kernels (`_decode_attn_gqa3_splitkv_p1/p2`) with reusable per-cache scratch buffers (`StaticDecodeCache.split_scratch`), reading K/V once per 3 Q heads across all 48 SMs (8 splits for SWA, 16 splits for Full). Cuts single-layer decode attention from **80 → 40 µs** (SWA 1K), **708 → 169 µs** (Full 8K), **1,390 → 394 µs** (Full 16K), and **3,035 → 581 µs** (Full 32K, **5.2x faster**, 231 GB/s).
  - **Prefill:** Added split-loop FlashAttention-2 with hardware `tl.exp2` (Loop 1 runs mask-free, bias-free attention for `dist >= REL_EXTENT`; Loop 2 handles the `REL_EXTENT` diagonal band, with `BKV=64` for long full attention). Eliminated `.contiguous()` copies on strided `sinks` and `gate` slices from fused projection splits. (Also benchmarked vLLM-style sheared bias at `64x64`/`128x64` — slower on SM 12.1 due to 99 KB shared-memory/register pressure vs `32x32`/`32x64`.)
- **`inkling_server/convolution.py` — Zero-copy static conv & fused dynamic short conv:**
  - Rewrote static prefill conv (`_short_conv_prefill_zerocopy`) to read directly from strided `[B, T, C]` + the 4-token `[B, C, 4]` cache state and update the cache with only the final 4 tokens (36 KB instead of 37.7 MB FP32 transpose + concat).
  - Added fused Triton kernels for `Inkling2LoopDynamicShortConvolution` (both M=1 decode and zero-copy prefill), dropping 8K dynamic conv from **100.8 ms → 5.5 ms** (**18.4x faster**).
- **`inkling_server/residual.py`, `inkling_server/message_gate.py`, `inkling_server/clipping.py`, `inkling_server/norms.py`:**
  - Parallel H-split decode residual (`_residual_decode_p1/p2`) cuts 120-call decode residual from **1.66 ms → 0.46 ms** (**3.6x**); prefill residual avoids 3D `(ROWS, QS, BLOCK_H)` register bloat and supports zero-copy strided block slices.
  - Tiled decode `_gate_mix_tiled` (`BLOCK_H=32`, 72 CTAs vs 2,304); prefill message gate fuses `rms_norm` into `down_proj` (`_inv_rms_pair_kernel` + `_gate_down_fused_prefill`), eliminates the 75 MB `[T, 2H]` intermediate and strided message copies, and uses Tensor-Core `tf32` in `_gate_mix_prefill` (**365 → 215 ms**).
  - Strided `_clip_strided` with direct `transpose_output=True` writes `[1, H, T, D]` directly from fused QKV splits with zero copies; `rms_norm` supports direct `out_dtype=bf16`.
- **`inkling_server/loop_opt.py` & `inkling_server/engine.py`:**
  - Added `install_fused_loop(model)`: fused sigmoid+bias+top-8+normalize router kernel (7 launches → 1, **0.67 → 0.13 ms/tok** in decode), fused decoder-layer forwards eliminating FP32 round-trips, preallocated zero-copy `block_states` buffer (in both prefill and `StaticDecodeRunner`), prelude `attention_input` reuse across all 3 loop passes, and skipping unused causal mask & `get_relative_distance` allocations during prefill (saves ~670 MB per 4K chunk).
  - Raised `prefill_chunk` in `engine.py` to `4096` (`2048` above 32K) and added `_warmup_large_prefill_tiles()` during `load()` so `BM=64/128` MoE and `BKV=64` attention tiles are pre-compiled with zero first-prompt JIT stall.

### Verification

- **Full Python suite:** 54/54 tests pass (`test_api`, `test_voice`, `test_mcp`, `test_search`, `test_fs`, `test_memory`, `test_applet_presets`, `test_tool_protocol`, `test_service_concurrency`, `test_quantized_matmul`, `test_message_gate`, `test_short_convolution`), including new tests for W4A4/W8A8 grouped MoE vs cuBLASLt `F.scaled_mm` (`rel_err = 0.0017` on real weights), GQA-3 Split-KV decode attention, zero-copy static & dynamic short conv across chunks, and strided prefill message gate.
- **Real-checkpoint checks:** Determinism (`max_diff = 0.000000`), Layer 0–2 chunking bit-exactness on identical inputs (`max_diff = 0.00000` for L0 attn/conv/residual and L1 experts across `T=1024` vs `T=512`), `Prefill(513)` vs `Prefill(512)+Decode(1)` (`top1=True`, `5/5` top-5 overlap), and 7.5K / 16.5K needle-in-a-haystack accuracy.

### Remaining Frontier Opportunities

1. **Prefill CUDA Graphs** (per fixed chunk size, e.g., 4096) for small launch-overhead reduction on chunked prefill.
2. **Dense Attention Projections (now the #1 bottleneck in both prefill and decode):** `sliding_attn` BF16 QKV/Gate/O projections account for 565 ms (28%) of 8K prefill and 10.3 ms (49%) of short-context decode (plus 3.5 ms `lm_head`). Further single-token decode speedups beyond ~40–44 tok/s require either FP8/INT4 weight quantization of the dense attention/lm_head matrices or speculative decoding (if a future checkpoint ships MTP weights).
3. **Batched Q/K/V message gate fusion** in `SlidingLoopDecoderLayer` (reading shared `hidden_states` once across Q, K, V gates instead of three times).

---

## 2026-11-27 — Kernel review and prompt-processing (prefill) speedup

### Summary

Prefill throughput on a synthetic full-size Inkling 2 Mini went from **947 tok/s to ~2,000–2,250 tok/s**. That model has the real dimensions, the real NVFP4/MXFP8 layer layout and random weights. The changes are new grouped MoE kernels, fused kernels to replace slow reference fallbacks, and a new prefill attention kernel. A CUDA-graph decode precision bug was also fixed. Every new kernel was checked against the Transformers reference, and outputs match to bf16 rounding.

None of this has been run on the real checkpoint yet. The server must be restarted (`Restart Inkling Studio.cmd`) to load the new code. After that, compare against the last real-model measurement: **617 tok/s** prefill on a 7,681-token prompt, from `/api/status`.

### Benchmarks (synthetic full-size model, 8,192-token prompt, idle GPU)

| Step | Chunk 1024 | Chunk 2048 | Chunk 4096 |
|---|---|---|---|
| Baseline (original code) | 947 tok/s | — | — |
| + new grouped MoE kernels | 1,459 | — | 937* |
| + fused residual / message gate / short conv | 1,965 | 2,122 | 2,258 |

\* Before the fused kernels, larger chunks were *slower*, because the reference fallbacks scaled badly.

After the attention change, measured on a 16,384-token prompt: 2,099 / 2,001 tok/s with chunk 4096 (two runs), and 2,248 / 2,257 tok/s with chunk 8192. The longer prompt adds more full-attention work, so these numbers aren't directly comparable with the 8K table. The engine still uses `prefill_chunk = 1024` (512 above 32K tokens) in `engine.py`; see Next steps.

Attention kernel alone, at 4096 query tokens:

| Case | Before | After |
|---|---|---|
| Sliding window, KV 4096 | 4.5 ms | 2.7 ms |
| Full attention, KV 8192 | 17.6 ms | 12.4 ms |

Benchmark caveat: the Inkling server was serving requests on the same GPU during part of this work. Only measurements taken with the GPU idle are listed here.

### Where the time went (baseline profile, 8K tokens, chunk 1024)

| Component | Time |
|---|---|
| MoE | 5.0 s, including CPU sync stalls |
| Sliding attention | 1.1 s |
| Message gates | 0.8 s |
| Block attention residuals | 0.75 s |
| Full attention | 0.5 s |
| Short convolutions | 0.4 s |
| Message residual | 0.2 s |

- **MoE problems:**
  - `_build_expert_tiles` called `.tolist()` in every MoE layer of every chunk. That made the CPU wait for the GPU, leaving the GPU idle for about 1.1 s per 8K tokens.
  - The kernels decoded FP4 with about 10 integer ops per weight.
- **Reference fallbacks:** message gates, residuals and convs fell back to the reference PyTorch code for any multi-token input, with heavy fp32 copy traffic. This GPU has only about 273 GB/s of memory bandwidth, so that traffic is expensive.

### Changes

**`inkling_server/quantization.py`: grouped MoE prefill (NVFP4 and MXFP8)**
- **Routing:** the routing/tile build is fully on the GPU, with no host sync (`_routing_tiles` plus `_expert_tile` inside the kernels).
- **NVFP4 dequant:** uses the hardware `cvt.rn.f16x2.e2m1x2` instruction (inline PTX, verified on sm_121a), then a packed `mul.f16x2` by the block scale, then FP16 tensor-core MMA. E2M1 × E4M3 is exactly representable in FP16, so the dequant is lossless. It happens in registers, one tile at a time; no dequantized weights are ever written to memory.
- **Combine step:** the down kernel writes each slot's BF16 output back in slot order, and a deterministic gather kernel combines them (no atomics, no `index_add_`). Rounding now matches the reference, which rounds the expert output to BF16 before applying the routing weight. The old kernels rounded differently on the decode path and the prefill path.
- **Tile shapes:** chosen per average tokens per expert (`_grouped_config`).
- **Decode kernels:** the down-projection reduction now uses the same reference rounding.
- **Measured:** 12.4 → 5.5 ms per MoE layer at 1,024 tokens, and 3.8 µs/token at 4,096 tokens versus 12 µs/token before. Error against an exact PyTorch dequantized reference is about 4e-4 relative, half the old kernels' error.

**`inkling_server/residual.py`: block/message attention residuals**
- One kernel handles any token count. It's two-pass and column-tiled, so register use is bounded; the old decode kernel padded to `[next_pow2(C+1), 4096]` per program and spilled.
- It replaces the reference eager-attention fallback during prefill.

**`inkling_server/message_gate.py`: multi-token message gates**
- **Norm kernel:** a fused norm kernel feeds the same BF16 down-projection GEMM the reference uses.
- **Forget/gain projections:** a fused kernel computes them with FP32 (IEEE) `tl.dot`, then applies tanh and the mix, so the `[T, H]` intermediates are never materialized.
- **tanh:** switched from `2σ(2x)−1` to `libdevice.tanh` (decode as well).

**`inkling_server/convolution.py`: multi-token short convolution**
- A fused causal depthwise conv with the scaled residual, reading the context the cache returns.
- Bit-exact with the reference, with and without a cache, across chunk boundaries.

**`inkling_server/attention.py`: prefill attention**
- **New kernel:** `_prefill_attn_relbias_kernel` computes the relative-position bias in-kernel. Each (BQ, BKV) tile only spans BQ+BKV−1 distances, so the kernel computes `rel_states[BQ,16] @ proj[16, window]` on tensor cores (rounded to BF16 like the reference matmul) and picks the diagonal band with `tl.gather`.
- **Memory saved:** the ~200 MB `[T, heads, 1024]` bias tensor per layer per chunk is no longer written or read.
- **Removed:** the old materialized-bias kernel. The existing eager-reference test now targets the new kernel, with more shapes.

**`inkling_server/cuda_graph.py`: decode precision bug**
- The CUDA-graph decode path applied the final logit softcap (30.0) to **BF16** logits. The reference converts to FP32 first (`lm_head(...).float()`).
- The error was up to 0.12 logits at high logit values, on every generated token after the first. Fixed.

**`tests/test_quantized_matmul.py`**
- The prefill attention test now covers the new kernel with more shapes, including q < kv and sliding windows.

Backups of the pre-change kernel files were saved to the session scratchpad (`backup/`). The scratchpad is temporary. The repo has a lot of uncommitted work from before this session, so diff these files carefully if anything needs reverting.

### Verification

- `python -m unittest tests.test_quantized_matmul tests.test_message_gate tests.test_short_convolution` passes: 8 tests, covering the eager-reference attention tests and the CUDA-graph decode vs dynamic-cache test.
- **MoE (NVFP4 and MXFP8):** compared against exact PyTorch dequantized experts at T = 1, 7, 16, 37, 300 and 2048, covering both the decode and grouped paths. All within bf16 rounding (relative error ≤ 4.7e-4).
- **Residuals, gates and convs:** compared against the unpatched Transformers modules over several token counts, block counts, dtypes and chunked caches. Conv is bit-exact; the others are within about 1e-5.
- **Per-layer, full-size synthetic model:** each decoder layer was run on captured real inputs, reference vs optimized, for all layer types, loop passes with messages, NVFP4 and MXFP8. With the reference's routing replayed, every layer matches to **1 bf16 ulp**. Without replay, 1–3% of tokens pick a different top-8 because of near-ties with random router weights. Any two valid bf16 implementations would show that.
- **Why not end-to-end logits:** this check is uninformative on random weights. The unmodified reference alone gives entirely different logits chunked vs unchunked (1.6% top-1 agreement), because a random 48-pass looped model is chaotic. End-to-end validation needs the real checkpoint.

### Research: upstream Inkling implementations (vLLM and SGLang)

The checkpoint ships only the Transformers reference (`modeling_inkling2_loop.py`). Both vLLM and SGLang have official Inkling 2 implementations, each with a dedicated sm_120/121 path. The vLLM recipe lists DGX Spark (GB10, the same class of GPU as this machine) as verified. In vLLM the code lives under `vllm/models/inkling2/nvidia/`. In SGLang the model is at `python/sglang/srt/models/inkling_common/inkling2_*.py` and the kernels at `python/sglang/kernels/`.

**1. The experts are meant to run W4A4 / W8A8, not W4A16.**
- **The checkpoint says so:** `hf_quant_config.json` declares `required_activation_quantization`:
  - NVFP4 layers 0–19: per-token amax, 16-element blocks, E4M3 scales, `scale_selection_rule: fouroversix_mae`.
  - MXFP8 layers 20–23: 32-element blocks, UE8M0 scales.
- **Both upstream engines follow it.** vLLM's `ops/nvfp4.py`:
  - **Global scale:** per token, `amax / 1536` (6 × 256, which keeps the 4.0-candidate scale inside the E4M3 range).
  - **Block scale:** per 16-element block, both a 6.0-based and a 4.0-based scale are tried, and the one with the lower reconstruction error is kept (arXiv 2512.02010).
  - **Rounding:** the hardware `cvt.rn.satfinite.e2m1x2.f32` instruction.
  - **Output scale:** per row, `(x_amax · w_amax) / (1536 · w_denominator)`, applied after the GEMM.
- **MXFP8:** UE8M0 scale = round-up exponent of `amax/448` over 32-element blocks.
- **Pipeline:** the routing kernel quantizes tokens straight into tile-padded expert-sorted rows (`ops/moe.py`). The softcapped-SwiGLU kernel folds in the routing weight and quantizes the down-projection input (`ops/activation.py`).
- **vLLM's sm_120 GEMM (`ops/moe_sm120.py`) is pure Triton:**
  - NVFP4 uses `tl.dot_scaled(a, a_scale, "e2m1", w, w_scale, "e2m1")`, native FP4 MMA. It's tuned for Mini: BM=128, BN=128 (64 below a 256-row tile), BK=512, 8 warps.
  - MXFP8 is dequantized to BF16 for `tl.dot`.
- **SGLang:** uses FlashInfer CUTLASS `group_gemm_nvfp4_nt_groupwise` and a CuTe MXFP8 grouped GEMM on sm_120.
- **Our engine** (old and new kernels) computes W4A16. That's more precise, but it doesn't match the checkpoint's declared numerics or the official engines. The old unreachable fallback in `experts.py` *is* W4A4, but with a `6×448` global scale instead of the official `1536`.

**Tested here:** `tl.dot_scaled` with NVFP4 compiles to native `mma…kind::mxf4nvf4.block_scale…ue4m3` on sm_121a under the installed Triton 3.8, and is exact against a dequantized reference. On Mini's shapes at 4,096 tokens it reaches about 62–64 TFLOPS for gate-up (5.4 ms) and 47 TFLOPS for down (3.7 ms). Our W4A16 kernels take 9.1 ms and 4.1 ms, so native FP4 is about **1.45x faster on MoE GEMM time**.

**2. Attention (sinks plus relative bias).** Upstream *materializes* the bias as a sheared BF16 tensor `(T+128, H, rel_extent+256)`, with `shift_rel_proj` pre-building 8 shifted projection tables.
- **Sinks:** they are applied *after* attention as `out · sigmoid(gate) · sigmoid(lse − sink)` (`gate_sink`), which equals the extra softmax term.
- **SM12x kernel:** Triton (`ops/attention_sm90.py`). It packs the 3 query heads of each KV head into the M dimension (BLOCK_M=128, BLOCK_N=64, 8 warps).
- **SGLang:** folds the log-scaling tau into the relative states *before* the bias GEMM, and runs the bias projection on a side stream.

**3. Fused attention prologue** (vLLM `ops/sconv.py`, one Triton launch):
- K/V short conv, static or dynamic, with conv-cache read and write.
- K L2 clip, V RMSNorm and the KV-cache scatter.
- Q L2 clip × scale (× tau), and the relative-state clip.

**4. Residuals, gates and loops** (vLLM `nvidia/loop.py`, `ops/attn_res.py`, `ops/loop.py`):
- **Block stack:** preallocated as `(max_blocks+1, T, hidden)` and written in place (no `torch.cat`).
- **AttnRes:** one kernel scores all pseudo-queries and applies the next RMSNorm.
- **conv_mix:** each sublayer's output conv, residual add, next AttnRes mix and RMSNorm are fused. This is CUDA on Hopper/SM10x; on SM12x it's two Triton launches.
- **Prelude reuse:** the prelude's AttnRes mix is reused by every loop pass.
- **Messages:** all 4 message streams come from one `attn_res` call, with batched controller GEMMs.
- **Caches:** each loop pass of a core layer has its own KV and conv caches (as here).

**5. Other:**
- SGLang defaults Inkling to **full prefill CUDA graphs** (+14–17% at launch-bound shapes).
- Both use PDL (programmatic dependent launch) between the routing, GEMM and activation kernels.
- Router GEMM, top-k and quantization are fused for 16 tokens or fewer.
- Neither publishes prefill chunk-size guidance.

Sources:
- [vLLM blog: Inkling 2 Small day-0 support](https://vllm.ai/blog/2026-11-12-inkling2-small)
- [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Small.md)
- [LMSYS/SGLang Inkling day-0 blog](https://lmsys.org/blog/2026-07-15-inkling-day0-support)
- [Hugging Face Inkling blog](https://huggingface.co/blog/thinkingmachines-inkling)
- GitHub: `vllm-project/vllm` and `sgl-project/sglang`, at the paths above

### Review findings still open

1. **The engine still prefills in 1024-token chunks** (512 above 32K). Chunk 8192 was fastest in testing (2,250 tok/s at 16K tokens), with peak memory 23.2 GiB versus 21.75 GiB. Changing `prefill_chunk` in `engine.py` is a one-line change.
2. **Expert numerics: W4A16 vs the checkpoint's W4A4/W8A8.** This is a design decision. Matching the spec and upstream means porting vLLM's quantize → `tl.dot_scaled` → activation+quantize → combine pipeline, using the official `1536` global scale and the four-over-six rule. That gives about 1.45x on MoE GEMMs (roughly 10–15% end to end). It changes outputs slightly, toward what the model was calibrated for. Decode would need the same activation quantization for consistency.
3. **Long-context decode attention:** one CTA per head, with no split-KV, and GQA re-reads K/V 3x.
4. **Remaining reference-code overhead in prefill:** about 0.36 s per 8K tokens of fp32 conversion copies inside the HF decoder layers (`.float()` / `.to(dtype)`), plus `torch.cat` of the block stack. Fixing this means a fused decoder-layer forward with a preallocated block stack, like vLLM's `loop.py`.
5. **Prefill launch overhead:** a full-prefill CUDA graph per chunk size, like SGLang.
6. **Minor:** the ring-buffer `& (W-1)` assumes a power-of-two sliding window (true for 1024). `_expert_tile` assumes a power-of-two expert count (128).
7. **Correction to the first review:** I said there was no attention reference test. There was one (`test_fused_prefill_attention_matches_eager_reference` / `test_fused_decode_attention_matches_eager_reference`); it is now extended.

### Reusable tooling (session scratchpad, temporary)

- `prefill_bench.py`: synthetic full-size model prefill benchmark, with `--profile`.
- `prefill_modules.py`: per-module CUDA-event timing.
- `moe_check.py`: grouped/decode MoE vs exact dequantized reference.
- `fused_check.py`: residual / gate / conv vs unpatched Transformers modules.
- `layer_check_routed.py`: per-layer reference vs optimized, with routing replay.
- `dot_scaled_test.py` / `dot_scaled_sweep.py`: native NVFP4 MMA feasibility and tiling.
- `src/`: downloaded vLLM/SGLang Inkling sources.

Copy any of these into `benchmarks/` or `tests/` if they should be kept.

## 2026-11-27 — Frontend redesign: accessibility (a11y), internationalization (i18n), UX, visuals

### Architecture
- **`frontend/view/`** (new, browser-independent): every presentational component as a pure function of view models plus callbacks:
  - shell, top bar, sidebar, chat and messages, markdown
  - composer, settings dialog, browser panel, control deck
  - icons and accessible widgets
- **Tests:** because the package doesn't depend on the browser, it is unit-tested natively.
- **`frontend/main.go`:** now a thin host that owns state and I/O and maps them onto `view.Root`. `panels.go` and `markdown_view.go` were folded into `view/`.
- **`internal/l10n/`** (new, pure Go): embedded JSON catalogs for `en` (source), `es`, `de`, `ja` and `ar` (right-to-left).
- **`internal/domain/storage.go`:** `CompactThreadsForStorage` keeps saved conversations under the localStorage quota by dropping inline images from the oldest messages first. Before this, a few pasted photos could make `setItem` throw and crash the WebAssembly runtime.

### i18n
- **Catalogs:** every UI string, including voice status, errors, toasts and screen-reader announcements, comes from a catalog via GWC `i18n` (bundle, provider, plurals, locale number/relative-time formatting).
- **Direction:** `lang` and `dir` are set on `<html>`, and the CSS uses logical properties, so the Arabic layout mirrors automatically.
- **Language choice:** detected from the browser and persisted; switchable under Settings → Appearance & language.
- **Integrity tests:** `internal/l10n` checks that every locale has exactly the source key set, the same `{placeholders}` and an `other` plural form.

### Accessibility
- **Structure:** landmarks (banner, nav, main, complementary), skip links, a single `h1`, and a heading per message.
- **Accessible names:** every icon button has a name, and decorative SVGs and images are hidden from assistive technology.
- **Widgets:**
  - A WAI-ARIA menu button for conversation actions (arrow keys, Home/End, Escape, focus return).
  - Disclosure popovers with native checkboxes for tools and voice.
  - Settings as a portal-backed modal (`ui.AccessibleOverlay`: focus trap, inert background, Escape, explicit focus return) with a vertical tablist using roving tabindex.
- **Announcements:** reply completed, copied, model ready/asleep, conversation opened. Streamed tokens are not announced.
- **Motion:** reduced motion honours the OS setting, with an in-app "Reduce motion" override.
- **Forced colors:** supported.
- **Audit:** `frontend/view/audit_test.go` renders the real views in every locale and audits the HTML:
  - accessible names, labels, alt text, decorative icons
  - unique IDs and valid ARIA references
  - landmarks, tab semantics, `lang`/`dir`
  - no missing translations
- **Framework quirk:** `shorthand.Alt("")` drops empty alt text, so decorative images use `Attr("alt", "")`.

### UX fixes
- **Keyboard:** Shift+Enter inserts a newline (Enter used to always send); IME composition is respected; ↑/↓ prompt history works (↓ was missing).
- **Starter cards:** fill the composer instead of auto-sending.
- **Destructive actions:** delete and archive show an Undo toast.
- **Scrolling:** the transcript only auto-scrolls while you're near the bottom.
- **Status polling:** status is only published when it changed.
- **Markdown:** parsing is memoized per message (`UseMemoOf`).
- **Model state:** a header chip and an inline "Inkling is asleep" callout with a "Wake Inkling" button. Auto-load on typing (the v1.1.0 behaviour) is kept.

### Visual design
- **Design tokens:** dark and light themes plus system, contrast-checked.
- **Icons:** Lucide-geometry SVG set.
- **Mascot:** kept, with states: floating (ready), sleeping with "zz" (asleep), bobbing with a spinning ring (waking), haloed (thinking).
- **Animation:** staggered entrances, message, popover, dialog and toast transitions, typing dots, and a mic/wake pulse. All collapse under reduced motion.

### Verification
- Native: `go test ./internal/l10n ./internal/domain ./frontend/view`.
- Real browser: `internal/e2e/redesign_test.go` (Playwright) covers boot and landmarks, the skip link, Enter vs Shift+Enter, history, the rich reply, the settings dialog (tablist keys, light theme, Arabic RTL, focus return), the thread menu by keyboard with delete and undo, the asleep-model wake, the tools popover, and the phone-width drawer. Screenshots go to `test-artifacts/redesign-*.png`.
- **Bugs this surfaced, all fixed:**
  - Grid cells were taken by the live region.
  - A `<select>` reset during a GWC patch.
  - Focus was lost after a locale switch re-rendered the dialog trigger.
  - The mobile drawer's scrim caught the opening click.

### Notes
- **Concurrent sessions:** two Claude sessions edited `frontend/` concurrently during this work. Rebuild (`go run ./tools/build`) and hard-reload before judging behaviour; a bundle built mid-edit shows transient breakage.
- **Translation review:** the non-English catalogs were machine-authored and should be reviewed by native speakers.

### Frontend: GWC idioms, hook order, and close handling (2026-11-27)

- Root cause of the flaky UI (thread navigation, menus, select resets): 32 `GWC-RUNTIME-HOOK-ORDER` violations. `On*` props are positional hook slots, so handlers inside `if`/inline loops shifted slots between renders.
- Fix: every conditional interactive element is its own component, mounted via `If(...)`/`IfElse(...)`/`Switch`/`Cond`. Lists with handlers use `MapKeyedComponent`, and classes use `ClassNames`/`When`/`AttrIf`. `BrowserPanel` no longer early-returns. Settings tabs, panels, radio groups, voice chips and memory rows are now keyed components.
- `AccessibleOverlay` itself changes hook count between open and closed, so the settings dialog mounts it only while open.
- Every overlay closes through one `OnClose` path (Escape, backdrop and buttons), and focus returns to its trigger. Flash timers, preset fetches and toasts are cleaned up on unmount.
- Window close: `pagehide` flushes threads to storage and stops speech, dictation and wake listening. `visibilitychange`→hidden only flushes, so the wake word keeps working from the tray.
- Result: 0 hook-order, 0 hook-in-list and 0 GWC runtime diagnostics across the e2e flows. All 18 e2e tests pass.

### Frontend: UI bug sweep (2026-11-27)

Twelve user-facing bugs fixed, each with a Playwright regression test in `internal/e2e/uibugs_test.go`:

- Settings errors now appear inside the dialog. The shell behind it is inert.
- Browser Reload sends `browser_reload`. Every browser action reports failures. The console input clears after a successful run.
- Thread menus flip upward or scroll into view instead of being clipped by the thread list or sidebar.
- Copy uses an `execCommand` fallback on insecure LAN origins. It shows "Copied" only on success, otherwise a toast.
- The speed slider follows the selected engine (Magpie or Kokoro). Qwen3 shows that its speed is fixed.
- At ≤860px the grid has a single area. At ≤640px the model chip keeps its state label.
- Controlled values are re-asserted after each commit: selects and the thread filter.
- `NumberInput` keeps partial edits and commits only valid integers.
- Closing settings with unsaved edits discards them, with an Undo toast.
- The overlaid browser panel (≤1100px) has a scrim and closes on Escape. Arrow keys move focus along its tabs.
- Typing retries a failed model load, throttled to once every 15s.
- New: `view.DOMBridge`, a small set of DOM operations (value sync, popup direction, reveal) installed by the WASM host. In native tests it is a no-op.

### Frontend: second UI defect sweep + transcript follow (2026-11-27)
Regression tests: `internal/e2e/uibugs2_test.go`.
- Composer popovers at ≤640px span the composer instead of their narrow chip, so they stay on screen.
- Composer drafts (text and attachments) are per thread (`openThread`). New, switched, forked or deleted threads start clean, and returning restores the draft.
- Late results no longer replace the thread with a stale snapshot. TTS timings and the 3-turn title refinement go through `ChatCallbacks.OnThreadPatch` to the latest stored thread. `TitleRefined` is persisted, so refinement runs once, and a user rename wins over it. `domain.WithTTSMetrics` copies instead of mutating shared metrics.
- Multi-round tool turns: `VoiceController.RetargetSpeech` moves the speaking highlight and metrics to the follow-up message, which anchors the collapsed bubble.
- Error bubbles offer only copy and regenerate.
- `.applet-frame` uses a theme surface instead of `#fff`, so there's no white flash in dark mode.
- Transcript follow: a `chatStick` ref plus a post-commit layout effect (`followToEnd`). It follows new turns of any height and viewport shrinkage from the voice UI. It stops only when the reader scrolls up, which is detected both from scroll events and from the offset at the next commit, so a commit can't race the scroll event and pull the reader back down.
- Menu reveal measures the menu at the end of its pop-in animation, so the scale-in no longer leaves it a few pixels clipped.

### Inkling Remote: standalone phone app (2026-11-27)
The server-rendered remote chat is replaced by a standalone client-side app. It keeps its own state on the phone and manages its own connection.
- **Gateway, `internal/remote`:** `remote/main.go` is now a thin launcher.
  - Serves a static, installable shell: the manifest, plus `mobile.wasm` compressed with gzip and revalidated on every load.
  - JSON sign-in: `POST /gateway/pair` with the 8-digit code returns an HttpOnly, SameSite=Strict cookie valid for 30 days. Wrong codes are rate-limited to 5 a minute.
  - Other endpoints: `/gateway/health`, `/gateway/sign-out`, and `/gateway/wake`, which starts the Studio server.
  - Signed-in pass-through to Studio with streaming. Any tool group's `tools`/`call` endpoints are allowed, so new groups need no gateway change. Filesystem, browser automation, settings and decision admin stay on the laptop.
  - Guards: the Host header must match exactly; state changes and WebSockets need the app's own Origin; Studio sees its own loopback origin, never the phone's cookie.
- **Phone app:** `frontend/mobile_main.go` (`-tags inkling_mobile`) with views in `frontend/view/mobile.go` and `gwc_assets/src/mobile.css`, layered on `app.css`.
  - Screens: pairing, chats list, full-screen chat (composer with a single stop/send/mic button), and settings (model, voice, theme, language, sign out). Android back works through the History API.
  - Threads, drafts and preferences live in the phone's localStorage.
  - Reuses Studio's ChatRunner (tools, memory, auto-speak), VoiceController (dictation, wake word), transcript and Markdown.
- **Connection manager:** the rules (`domain.ClassifyConnection`, `ReconnectDelay`, `HealthPollInterval`) are pure and unit-tested.
  - States: online, laptop-offline (offers to start Studio), unreachable (1–30 s backoff with jitter and a countdown), offline, signed-out.
  - It re-probes immediately on `online`, on `visibilitychange`, and on Retry.
- **LAN HTTPS proxy (`tools/lan_https.py --mobile`):** now streams responses on one pooled client, allows 32 MB uploads, and forwards PUT and DELETE.
- **Nginx fragment:** `proxy_buffering off` and a 32 MB body limit.
- **Build:** `go run ./tools/build -target remote` builds `mobile.wasm` and `bin/inkling-remote.exe`; `-target all` includes both. `remote/launch.py` uses it. The old `phone_main.go` is removed.
- **Tests:**
  - `internal/remote/gateway_test.go`: shell and assets, guards, pairing and rate limit, proxy allowlist, streaming.
  - `internal/e2e/mobile_test.go`: pairing, chat, back navigation, persistence, sign-out, connection states. Runs on a 412 px touch device.
- **Studio follow fix:** pinning to the end now scrolls instantly (a CSS smooth scroll read back its starting offset). The reader's input (wheel up, touch drag, PageUp/↑/Home) stops following before a commit can win the race.

### Transcript: windowing, per-thread scroll memory, stable shell (2026-11-27)
- **Windowed transcript:** threads over 40 turns are windowed (`view.transcript`).
  - Only turns within about 1.5 viewports of the screen are rendered. Padding stands in for the rest, so a 400-turn thread keeps roughly 15 turns in the DOM.
  - GWC's `VirtualList` and `virtualization.List` need a fixed row height, so this measures each rendered turn's pitch after every commit and estimates unmeasured turns at the average.
  - The pure rules are in `domain/transcript.go`: `WindowForScroll`, `TurnPitches`, and `TurnWindow` with an open-ended `End = -1` so a followed window keeps the tail.
- **Scroll memory:** positions are stored per thread as `domain.ScrollAnchor` (the turn at the top plus an offset into it, or "at end"), in localStorage (`inkling-studio-scroll-v1` / `inkling-remote-scroll-v1`).
  - Writes are debounced, stale threads are pruned, and storage is capped at 500 entries.
  - A thread reopens where you left it, after a switch or a reload. A thread you left at the end reopens at the end and follows it.
- **Keeping the place:** padding and window changes aren't covered by browser scroll anchoring, so the transcript does it itself, with native anchoring off (`overflow-anchor: none`).
  - It records the top turn right before a commit and restores it after. It skips the restore if you scrolled in between.
  - A ResizeObserver corrects later shifts (fonts, images, applets), but only when the offset hasn't moved, so your own scrolling always wins.
  - Positions are measured with in-flight entrance animations jumped to their end, since mid-animation they read 12 px off.
- **Scroll listener:** the transcript uses one stable capture-phase listener instead of GWC's `OnScroll` prop. The prop could deliver a queued scroll to a handler already released by a re-render ("call to released function").
- **Sidebar fix:** hiding or showing the sidebar rebuilt the whole workspace, scrolling the chat to the top and reloading applets. The cause was the optional scrim and error banner sitting before the workspace in positional reconciliation. Shell regions are now keyed, and so is the phone app's connection banner.
- **Thread-switch fix:** removed Studio's delayed `scrollElementToBottom` on thread select. It could fire before the switch rendered and smooth-scroll the previous thread, corrupting its saved position. The post-commit pin already follows a new thread's end.
- **Tests:** `internal/e2e/transcript_test.go` covers a 400-turn thread in Studio and on the phone. It checks the bounded DOM, first and last turns reachable, and position kept across thread switches, a reload, and a sidebar hide/show.

### Chat polish: building applets, tool error cards, layout order (2026-11-27)
- **Building state:** while an applet or chart is still streaming (`MarkdownBlock.Open`: no closing fence yet), its card shows `AppletBuilding`. The newest 18 code lines flow up under a blur and mask, with a shimmer sweep, a blinking caret, a spinner, a "Building your app…" label and a live line count. The finished preview then fades in. It's keyed separately from `AppletCard`, so hook order stays fixed.
- **Tool runs:**
  - Consecutive identical runs collapse into one entry with a ×N badge (`domain.GroupToolRuns`).
  - Names are readable ("Applet preset source").
  - Summaries drop wrapping quotes and the diagnostic "(request <id>)" (`domain.CleanToolSummary`); that ID was what kept identical failures from merging.
  - Failures render as a compact two-line card instead of a tall monospace pill.
- **Read-aloud highlight:** now a soft gradient rail beside the reply instead of a pulsing ring around it.
- **Composer-above-transcript fix:** after the first message in a new thread, the composer jumped above the transcript. `Chat` swapped its root from the empty-state `<section>` to the transcript component, and GWC re-inserted the replacement after the composer. `Chat` now always renders through `transcript`, which renders the empty state in the same `<section>`. The composer is keyed too.
- **Tests:** `internal/e2e/applet_build_test.go` checks the building card (spinner, blur, code flowing in, no half-written iframe), the preview after, one ×2 error card, and the transcript staying above the composer.

### Applets blend into the chat (2026-11-27)
- **No box:** the fixed 440 px frame inside a box is gone. Applets render with no border or background, under a slim Preview/Code toolbar, at their own content height, with nothing scrolling or clipped inside.
- **Host kit (`internal/domain/applet_host.go`):** a small style and script, injected into every applet document (snippets, full HTML pages, charts) through `injectIntoHead`, which never puts anything before the doctype.
  - It makes `html`/`body` transparent and auto-height, which overrides `100vh` centering.
  - It reports the body's content height (`__inkling` "size") and applies the page's theme tokens sent back ("theme" → `--ink-*`, color-scheme).
  - The snippet wrapper and SVG charts take their colors from those tokens, so applets follow light and dark themes.
- **Page side (`installAppletBridge`, both apps):** answers "hello" with the theme and re-broadcasts it on theme change.
  - It sizes the frame whose window sent the report, clamped to 48–2400 px.
  - It freezes a frame that grows on more than 12 reports in 2 s, i.e. content chasing its own viewport. The sandbox is still `allow-scripts` only.
- **Fallback:** a frame that never reports (scripts blocked) appears after 1.6 s at 440 px with its own scrolling.
- **Known gap:** the Inkling Remote gateway's nonce-based CSP is inherited by srcdoc frames, so applet scripts (including the size report) don't run on the phone. A proper fix needs a separate frame origin; not done yet.
- **Test:** `TestAppletBlendsAndSizesToContent` uses a full-page calculator with its own background and `min-height: 100vh`. It checks the frame fits the content (~700 px) and stays stable, there's no box, the app is transparent and in the page's color scheme, and the controls are on top.

### Applets: embedded at full height, with Run/Stop controls (2026-11-27)
- **Problem:** apps whose wrapper was sized from the viewport (`height`/`min-height` in `vh`) grew with their own frame, tripped the growth guard and were left clipped in a small frame with an inner scrollbar.
- **Host kit:** before the first size report (and again on `load`), `vh`-based heights in the app's stylesheets and inline styles become `auto` (`max-*` become `none`). Inside an embedded applet "fill the screen" means "fit the content". If the guard still freezes a frame, the page posts `frozen` once and the app then scrolls inside rather than clipping.
- **Toolbar (`AppletCard`):** Preview / Code, **Run / Stop**, **Reload**, **Full screen**, Copy.
  - Stop unmounts the iframe, which ends the app's timers, audio and animation frames, and shows a "Stopped" card with a Run button.
  - Reload was a no-op (it only changed a data attribute); it now remounts a fresh frame.
  - Full screen shows the whole card (toolbar included) on the page's canvas via `DOMBridge.ToggleFullscreen`; only there may a tall app scroll.
  - The body is keyed inside `.applet-body`, so swapping code, stopped and running views never moves the toolbar. New `--border-dashed` token and `maximize` icon; strings in all five locales.
- **Tests:** `internal/e2e/applet_controls_test.go` (a `height:100vh` + `min-height:100vh` wrapper sizes to its content, stays stable, isn't frozen and has no inner scrollbar; Stop/Run, Reload gives a fresh frame, Code/Preview, full screen in and out) and `frontend/view/applet_card_test.go` (toolbar, translations, stopped card).

### Phone: photos from the camera or library (2026-11-27)
- **Attach menu:** the phone composer's attach button opens a menu (WAI-ARIA, opens above the composer) with Take photo, Photo library and File.
  - Take photo uses a hidden `accept="image/*" capture="environment"` input, which opens the rear camera on Android.
  - Photo library uses a multi-select image input.
  - The items run inside the tap, so the browser allows the picker.
- **Thumbnails:** photos appear in the composer as thumbnails in a horizontally scrolling row.
- **Downscaling (both apps):** images are prepared on the device (`prepareImage`, rules in `domain.PlanImage`). They're decoded with their EXIF orientation, so photos come out upright.
  - Anything over 1600 px on the long side or 1.5 MB, or in a format the model may not read (HEIC/AVIF/…), is drawn to a canvas and re-encoded as JPEG at quality 0.86, with a white background for transparency.
  - Small JPEG/PNG/WebP files and GIFs are kept as they are. Anything the browser can't decode is attached unchanged.
  - A 4032×3024 camera photo drops from about 10 MB of base64 to a few hundred KB, which matters over cellular and under the gateway's 32 MB body limit.
- **Test:** `internal/e2e/mobile_photos_test.go` checks the camera and library pickers opened from the menu (via Playwright's file chooser), the 3000×2000 → 1600×1067 JPEG scaling, small PNGs kept, thumbnails, and the photos going out with the message.

### Phone: Enter sends (2026-11-27)
- **The gap:** the phone composer advertised a Send key (`enterkeyhint="send"`) but had no key handling, so the key inserted a new line.
- **Enter sends:** Enter now sends when there's text or an attachment, the laptop is reachable and nothing is running. Shift+Enter keeps a new line, and Enter while an IME is composing (`isComposing` / keyCode 229) commits the composition instead of sending.
- **Android fallback:** some Android keyboards report their action key only as an `input` event of type `insertLineBreak`. That inserted break is removed and the message sent (`takeInsertedLineBreak`); GWC has no `beforeinput` prop.
- **LAN proxy fix:** it no longer lets httpx request gzip on the client's behalf; it forwards the client's `Accept-Encoding` or `identity`.
- **Test:** `internal/e2e/mobile_enter_test.go` covers Enter, Shift+Enter, IME composition, and the soft-keyboard line-break path.

### Design tokens (2026-11-27)
- **`gwc_assets/src/tokens.css`** is the one source of styling values, loaded before `app.css` and `mobile.css` on both page shells (Studio web host allowlist, gateway assets, build copy). It has three layers:
  - **Reference palette** (`--ref-*`, used only in tokens.css).
  - **Semantic tokens:** each color defined once with `light-dark()`; the theme is `color-scheme` on `<html>`, which replaced the duplicated light blocks for the media query and `data-theme`.
  - **Scales:** `--text-*` (10 steps), `--weight-*`, `--r-*`, `--space-*`, `--z-*` (named layers), motion and layout.
- **Migration:** `app.css`/`mobile.css` moved onto the tokens.
  - 26 raw colors became semantic tokens or `color-mix()` of one. They were dark-theme-only alpha teals, violets and scrims, which were wrong in light mode.
  - Also 108 font sizes (15 sizes snapped to the scale, at most ±0.5 px), 51 weights (13 → 6), 25 radii and 17 z-indexes.
  - The dark and light canvases resolve to exactly the old values.
- **Enforcement:** `internal/designtokens` (Go tests) fails on raw colors, sizes, weights, radii, large z-indexes, `--ref-*` outside tokens.css, and any undefined `var(--x)`. It also checks the shells load tokens first, and that the checker itself flags its rule examples. Exceptions need a `token-exempt` comment. Spacing isn't linted yet (the `--space-*` scale is for new rules).
- **Applet bridge:** token values are now expressions, so `appletThemeMessage` resolves each color through a probe element to plain `rgb()`, and treats `color-scheme: light dark` as the system scheme.
- **Docs:** `docs/design-tokens.md`, plus a rule in `AGENTS.md` (and `designtokens` added to its test command).
- **Live server:** restarted the gateway with the new binary and the LAN proxy as WMI-created processes. The previous proxy, launched from a tool shell, had been terminated along with that shell.

### Interaction tokens: hover, press, list entrance (2026-11-27)
- **Tokens:** `tokens.css` gains interaction and motion tokens:
  - state layers: `--state-hover`, `--state-press`
  - press scales: `--press-scale` / `-icon` / `-row`
  - hover lift: `--lift` / `--lift-sm`
  - timing: `--t-instant`, `--ease-in-out`
  - list entrance: `--stagger-step`, `--enter-shift`
- **State layer:** rows and list controls get a `::after` wash, so it works over fills and gradients without overriding them. It applies on hover (only under `@media (hover: hover)`, so touch never shows a stuck hover) and on press (darker wash plus a small push):
  - thread rows, menu items, disclosures, chips, segmented buttons and settings tabs;
  - phone thread rows and the bottom navigation.
- **Press and hover scales:** existing button and round-button press scales and card lifts now use the tokens. Search hits lift on hover.
- **Staggered lists:** threads, menus, tool runs, search hits, attachments and phone settings cards rise in one after another (`list-in`, fill `backwards` so it never pins `transform`). This replaces the per-item fade/rise animations.
- **Opt-in classes:** `.pressable` and `.stagger` for new features.
- **Reduced motion:** also zeroes `animation-delay`, so staggered items never wait.
- **Lint:** transition durations must use `--t-*`. The only exemptions are the reduced-motion overrides; one raw 120 ms became `--t-fast`.
- **Test:** `internal/e2e/interaction_test.go` checks a thread row's hover wash, the different press wash with a scale under 1, and the staggered delays.

### Whole design language as tokens (2026-11-27)
- **One home for raw values:** `tokens.css` is now the only file with raw design values. It adds:
  - **Space and sizes:** a 2 px space grid (`--space-N` = N × 2 px) for margins, paddings, gaps, offsets and small dimensions, plus named component dimensions (controls, icons, touch, switch, widths and heights of bubbles, dialogs, popovers, toasts, code/table/reasoning panes, mascot, thumbnails, phone shell).
  - **Borders and focus:** `--border*`, `--border-width*`; `--focus-outline*` and offsets.
  - **Shadows and effects:** rings (`--ring-*`), button and accent shadows, glows, drop shadows, glass and scrim blurs, the page canvas, link and select decoration.
  - **Type and opacity:** line heights (`--leading-*`) and letter spacing (`--tracking-*`); opacity roles (`--opacity-*`).
- **Migration:** about 800 replacements across `app.css` and `mobile.css`. Odd pixel values snapped to the 2 px grid (±1 px). The phone shell's local custom properties moved into tokens.css as `--phone-*` / `--touch`. Visual check in Studio dark/light and the phone showed no regressions.
- **Lint (`internal/designtokens/language_test.go`):** every declaration outside `@keyframes` is checked whole (multi-line too) for raw px in spacing, sizes, grid tracks, offsets, borders, outlines, shadows, filters, backgrounds, masks and link decoration, and for raw line-height, letter-spacing and opacity. It also enforces the breakpoint set (640/720/860/1100) and forbids defining custom properties outside tokens.css. Probe violations were all caught.
- **Docs:** `docs/design-tokens.md` documents the full language, plus `AGENTS.md` and the package doc.

### Splash screen and playful motion (2026-11-27)
- **Splash:** one shared component, styled in `app.css` and used by both shells, replacing the old `.boot`/`.m-boot` screens.
  - Drifting ink blobs (morphing border-radius) and eight rising bubbles.
  - The mascot drops in with squash and stretch, then wiggles over a breathing shadow.
  - An "Ink·ling" wordmark that hops in letter by letter and waves.
  - Quirky status lines that rotate in the stored or browser language (en/es/de/ja/ar).
  - A real download-progress bar. The inline loader counts decoded bytes from `Content-Length`; the gateway adds `X-Decoded-Length` for its gzip bundle, and the LAN proxy forwards it.
- **Exit:** `hideBootScreen` plays an ink-wipe exit (`clip-path` circle plus mascot zoom), then hides. It hides immediately under reduced motion (system or the app's setting). The splash ignores pointer events while leaving.
- **Playful motion:**
  - messages: user bubbles pop from the composer side, Inkling's swing in (mirrored in RTL);
  - icons: tilt on hover; copied ticks and finished tool chips pop-spin; failed tools and banner/connection icons wobble;
  - fields and checkboxes: `aria-invalid` fields shake; checkboxes pop;
  - surfaces: toasts, dialogs, menus, popovers and banners use `--ease-bounce`;
  - small touches: reminders ring their bell, the mascot jiggles on press, and the model dot has a heartbeat while waking;
  - phone: directional screen slides, the active tab hops, the new-chat button nudges every few seconds.
- **Tokens:** `--ease-bounce`, `--ease-in`, `--t-playful`, `--t-splash-exit`, `--tilt`, `--tilt-scale`, plus splash sizes. Keyframes hold the motion shapes. The design-token lint passes.
- **Tests:** `internal/e2e/splash_test.go` covers both shells (wordmark, status line, progress reaching 100, ink-wipe exit then hidden), checks that reduced motion skips the exit, and checks the message entrance animations. The gateway test asserts `X-Decoded-Length`.
