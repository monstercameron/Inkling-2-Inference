# Inkling 2 Mini custom inference plan

## Continuation update — November 25, 2026

The loading bar reports weight-reading progress for both model and projector, and structured JSON response modes are available in Settings and the OpenAI-compatible API. The November 26 lightweight run passed 40 Python tests, the UI suite, and a live browser-panel navigation/DOM/console test. These tests include simulated generation; they do not establish full-model tool selection, compaction quality, or structured-output quality. Structured-output validation also rejects non-JSON NaN and infinity values.

The expanded model and projector loaded in a monitored run at approximately 49.26 GiB of GPU allocation, but a subsequent full-model feature run stalled and did not produce even its initial status log. Therefore it is not established whether that run reached inference or why it stalled. Earlier memory-pressure problems are still unresolved. Do not treat loading as proof that generation is reliable, and monitor system memory and responsiveness before further full-model work. Windows Update has also initiated repeated planned restarts and interrupted testing; check that the machine is stable before a longer run. Do not assume the server is still running after a restart.

A small randomly initialized model matched chunked and unchunked FP32 prefill to within about 9e-8 maximum logit difference. A separate small CUDA experiment found and corrected BF16 convolution-weight rounding in the optimized single-token kernel; the targeted test now covers FP32 and BF16 inputs and weights, and checks the cached state. The checkpoint's convolution weights are FP32, so this correction does not establish the cause of its earlier chunked-prefill discrepancy. Full-checkpoint comparisons remain necessary.

A further small-model comparison isolated a BF16 message-gate down-projection rounding difference for one-token chunks. The kernel now mirrors the reference's input and output casts, with a mixed-precision regression test; the tested small-model chunked and unchunked logits matched after the fix. The sampled checkpoint message-gate weights are FP32, so this does not by itself explain the full-checkpoint discrepancy either.

A larger randomly initialized model using the checkpoint's mixed-precision pattern showed some chunked-prefill differences even with the unmodified reference implementation. Its optimized one-token expert path had an additional difference traced to the softcap approximation. Replacing that approximation with CUDA tanh matched all sampled expert stages and removed the additional difference in this test; a GPU regression test covers activation and output. A standalone expert benchmark measured 0.49 ms for the Triton path versus 1.94 ms for the gather-based comparison on this run. These small-model and kernel results do not substitute for full-checkpoint numerical and throughput testing.

Tracing the small reference model showed tiny FP32 normalization differences before BF16 rounding, followed by larger differences in later layers. The repeatable `tests.verify_small_prefill` diagnostic reports chunked-versus-unchunked logits for the reference and optimized paths on this random mixed-precision model. It is evidence about that reproduction, not a proof of the full-checkpoint discrepancy's cause.

The vision projector loader now reads GPU-bound weights through an 8 MiB host buffer, with cancellation and progress checks between chunks. A standalone comparison independently read and matched all 422 actual projector tensors, and a red-image vision forward pass produced finite features of shape `[4, 2304]`. This reduces temporary host buffers but has not been shown to resolve the full-model memory pressure. Run `python -m tests.verify_vision_weights` in the project environment to repeat this projector-only check.

The experimental compact-expert kernel now uses the same CUDA tanh softcap as the expanded kernel. Its sampled-weight comparison covers 128 intermediate channels and both quantized down-projection formats; it passes against the expanded path. It remains disabled in the server until the full-model memory, correctness, lifecycle and performance checks below pass.

The text loader and engine now have an internal `compact_experts=True` option that retains supported packed expert tensors, validates their logical and packed shapes, records their formats, installs the expert dispatch, and reports chunk progress. The default remains expanded and the server does not expose the option. Small fake-checkpoint and engine-lifecycle tests cover both branches, and the packed reader was exercised against full-size real expert tensors; a complete compact text-model load has not been run.

Windows physical-memory availability and commit headroom are now displayed in Settings and returned by `/api/status`, even while the model is unloaded. CUDA identifies the GPU as integrated and reported a different total from NVIDIA's dedicated 96 GiB budget. One 512 MiB CUDA allocation coincided with reduced Windows physical and commit headroom; this small observation does not predict full-load behavior.

`benchmarks.benchmark_compact_experts` compares eight full-size sampled experts, both down-projection formats, single-token decode and a 16-token prefill. Sampled compact weights used 36.7–44.3 MiB versus 121.5 MiB expanded; tested outputs matched on this machine. Timings varied considerably across runs, and this does not model the whole checkpoint or establish a practical speedup. The prefill comparison also excludes the rest of the model and longer contexts.

GGUF metadata estimates 49.22 GiB of expanded model/projector weight payload, versus 18.85 GiB if only expert weights remained compact; KV cache, temporary allocations, CUDA overhead and Windows residency are excluded. A monitored probe loaded one layer's 0.69 GiB of compact expert weights: Windows available memory fell from 12.95 to a minimum of 12.02 GiB during the process, and recovered after it exited. This limited probe does not establish how a full compact load behaves. Repeat with `python -m benchmarks.estimate_weight_storage` and `python -m benchmarks.probe_compact_layer_memory` in the project environment.

`tests.verify_compact_layer` loaded full-size packed expert tensors and compared decoding for indices spread from 0 through 127 against independently expanded selected experts, using both down-projection formats and three inputs. A 16-token prefill with the same indices and a two-token test with the real layer-0 router were also compared. All sampled outputs matched in the latest run; minimum observed Windows available memory was 10.82 GiB. This checks one tensor pair at a time, not the complete model or multi-token prefill across all layers.

`Restart Inkling Studio.cmd` now detects the server's port even when Windows omits the socket state, verifies the owning command, unloads the model and waits for the old process to exit before starting a replacement. A real unloaded-server restart was verified with a changed process ID. Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\restart.ps1 -NoBrowser` for a restart without opening a browser.

## Update — November 24, 2026

The application now includes a shared isolated Edge browser panel and browser tools for the model. The panel displays a periodically refreshed browser screenshot and offers address navigation, clicks, keyboard input, DOM and console inspection, and a JavaScript console. The model can call browser tools when explicitly enabled in the panel; the UI executes calls and returns results as tool messages. This uses Playwright and the installed Edge in an isolated browser context. A real HTTP page, DOM inspection, JavaScript evaluation, console capture, screenshot, browser API, and simulated multi-step chat tool loop passed. Actual tool choice by the full Inkling model has not been retested.

Automatic context compaction was added to inference, enabled by default with configurable threshold and recent-turn count. It preserves system/developer messages, retains complete recent user turns and tool-call exchanges, summarizes older turns using the same model, caches recent summaries in memory, and leaves saved UI history unchanged. Summaries may omit details; model-backed compaction quality is not yet validated. Tests use the real tokenizer and synthetic logits, including summarization, caching, oversized and multi-chunk histories. The browser session is separate from the model and the server can run with the model unloaded.

## Status and continuation — November 23, 2026

The chat UI now keeps message nodes stable during streaming and highlights fenced code locally. The server code accepts OpenAI-style function definitions and tool-result messages, returns tool calls in streaming and non-streaming completions, and accepts optional client-provided skill instructions. Tool execution remains the client's responsibility. The tokenizer/template round trip, API behavior and browser streaming were tested with synthetic output; actual model-generated tool calls remain unverified. A server restart is required for the new API code. `Restart Inkling Studio.cmd` unloads and restarts the server; the model must then be loaded again. The model was loaded on the existing server during this work, so that session was left running.

The project has a functional local chat server and UI, but it is not yet fully validated. The model was unloaded after load tests caused severe Windows memory pressure; the server process had to be stopped while cleanup was stalled. The server was subsequently restarted with the model unloaded at http://127.0.0.1:8297. Check the current state before loading, and preserve other running workloads.

### Implemented and tested

- The OpenAI-style `/v1/models` and `/v1/chat/completions` endpoints support the subset documented in `README.md`, including text, image inputs, streaming, usage, stop strings and generation settings. Previous full-model requests produced a greeting, recognized red and blue images, recalled a word across turns, and handled a 4,216-token prompt. The chat UI supports model management, settings, image attachments and streamed replies.
- The engine uses PyTorch and the Transformers Inkling architecture, plus custom Triton kernels and a bounded-file-buffer GGUF loader. The full expanded model and projector previously loaded with about 49.26 GiB of PyTorch GPU allocation. The observed time to first token for a 4,216-token prompt was around 9 seconds in one earlier run. Decode and overall rates are now reported separately.
- This continuation added OpenAI-shaped API errors, tests for API and unload races, cancellation during generation and loading, and chunked file reads. Tests covered API behavior, lifecycle races, real sampled quantized weights, and the chat UI's attachment and streaming behavior. Cancellation is now checked inside large quantized weight transfers; this final change has only the targeted test, not a subsequent full-model load test.
- An experimental compact-expert Triton kernel passed small sampled expert tests but has not passed a full-model load or inference test. It is not offered by the server settings. `compact_experts.py` and `tests/test_compact_experts.py` remain research code, not a validated inference path.

### Blocking issues and next steps

1. Investigate Windows/CUDA memory residency before another full-model load. In one expanded load, GPU allocation reached about 49.26 GiB and minimum available Windows memory was 6.65 GiB. Subsequent compact and expanded loads triggered severe paging despite substantial free GPU memory. A monitor canceled the final expanded load at about 3.64 GiB available, but memory continued falling and cleanup stalled; the project server process was stopped. The exact cause is unknown. The model is not currently suitable for unattended loading under these conditions.
2. Once the machine has recovered and sufficient headroom exists, verify full load, real text and image requests, cancellation and unload with the latest loader. Monitor Windows available physical and commit memory as well as GPU memory, and avoid launching unrelated GPU tests simultaneously. Do not assume the process-level GPU budget limits host memory consumption.
3. Compare cached decoding and chunked prefill more broadly against a trusted reference. The first five greedy tokens matched in a limited earlier comparison, but some logits and probability distributions differed; chunked and unchunked prefill also differed. Resolve or bound those differences before claiming reference equivalence.
4. Validate longer contexts progressively. The advertised 1,048,576-token context is a model limit, not a tested capacity on this machine. The largest recorded test used 4,216 prompt tokens.
5. Only enable compact expert storage after full-model numerical, lifecycle, memory and throughput tests pass. Investigate its load-time Windows memory behavior first; preserve the expanded baseline for comparison.

Run lightweight checks from the project folder with `.\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_service_concurrency`. `tests.test_streamed_weights` and other GPU tests use the installed CUDA environment; full-model tests allocate tens of GiB and can affect system responsiveness. See `README.md` for startup and API usage.

## Goal

Build our own local inference engine for Inkling 2 Mini on Windows ARM64 and the NVIDIA RTX Spark N1X, using the existing GGUF model and image projector.

## Core libraries

- PyTorch with NVIDIA CUDA support for Windows ARM64 supplies tensor operations, GPU memory management and an initial correctness implementation.
- Triton for Windows supplies custom GPU kernels for performance-sensitive operations. Pin a release compatible with the chosen PyTorch version and validate it on this machine.
- Small supporting libraries handle model metadata, tokenization and image processing. The custom engine owns request handling and the generation loop, and the Transformers PyTorch implementation supplies the model layers and KV cache.

The installed model is LM Studio's Q4_K_M GGUF. Its format is different from the original model's NVFP4/MXFP8 safetensors, so native FP4 performance cannot be assumed for this file.

## Work

1. Set up an isolated Python environment and verify the native ARM64 PyTorch CUDA build and Triton on the N1X. Run a small GPU kernel and check its output and device. Record versions and setup.
2. Inspect the GGUF metadata, tensor layouts, tokenizer, chat template and image projector. Map the architecture and numerical operations to the original model implementation and identify every quantization type used by the existing files.
3. Implement a GGUF reader and weight loader, using existing format and tokenizer libraries where appropriate. Implement correct dequantization as a baseline. Avoid expanding all weights blindly because the resulting memory footprint needs measurement.
4. Implement the text model in PyTorch: embeddings, the three-pass loop, attention and position handling, attention residuals, expert routing, normalization, output projection and a separate KV cache for each required layer/pass. Confirm behavior against the model configuration and reference implementation.
5. Implement prompt processing, incremental decoding, sampling, stop tokens, chat templates, streaming and context management. Provide a reusable Python interface and a terminal chat entry point.
6. Add the vision encoder and projector using the existing image file. Match image preprocessing, patch layout and insertion into the model input to the official implementation. Test image-grounded questions alongside text-only inference.
7. Compare intermediate tensor outputs and logits with a trusted reference under matched settings. Run real text, multi-turn and image prompts. Check GPU utilization, peak memory, time to first token and tokens per second. A reference checkpoint or temporary reference environment may be needed for these comparisons.
8. Profile prefill and decoding. Add Triton kernels for the measured bottlenecks, prioritizing Q4_K_M dequantization/matrix operations, expert routing and attention where appropriate. Compare each kernel with the reference numerically, then remeasure speed and memory.
9. Document installation, commands, configuration, compatibility, benchmark settings and results. Assess longer contexts after the baseline works, including KV cache memory use.

## Key constraints

- The user's existing files remain in their LM Studio model folder and are referenced by path.
- The model supports up to 1M tokens, but achievable context depends on measured memory use and performance.
- PyTorch and Triton are installed in the project `.venv` and were verified on the GPU. The system Python was not modified by that installation.
- The separate image projector was loaded and tested with single and multiple image prompts. Broader vision validation remains open.
- The original model's optional speculative decoding is a later optimization if compatible weights and a correct implementation are available.

## Sources

- Model card and architecture: https://thinkingmachines.ai/model-card/inkling-2-mini/
- Existing GGUF model: https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF
- Official model and checkpoint: https://huggingface.co/thinkingmachines/Inkling-2-Mini
- PyTorch Windows ARM64 CUDA: https://docs.pytorch.org/get-started/additional-platforms/
- Triton Windows ARM64 releases: https://github.com/triton-lang/triton-windows/releases

## Model configuration verified from Thinking Machines and Hugging Face

- The decoder has 24 stored layers. Run layers 0–5 once, layers 6–17 three times with shared weights, then layers 18–23 once. Maintain the correct KV and short-convolution state for each executed layer visit.
- The text hidden size is 2304. Attention uses 24 query heads, 8 KV heads and a head dimension of 128. Each six-layer block contains five sliding-window attention layers and one full-attention layer. The sliding window is 1024 tokens.
- Each layer routes a token to 8 of 128 experts. Expert intermediate size is 1152 and route scale is 8.0. Reproduce the learned cross-pass messages, rank-64 gates, attention residuals, relative positions, attention sink, output gates and full-attention convolution as defined by the reference implementation.
- Maximum model context is 1,048,576 tokens. Runtime allocation and feasible prompt length require measurement.
- The official generation config specifies sampling enabled, temperature 1.0, EOS token 200006 and padding token 199999. It does not specify top-p or top-k. Read generation controls and tokens from the active checkpoint and test them before choosing additional defaults.
- The official chat template defaults reasoning effort to high (0.9), supports named levels from none to xhigh/max, and uses model-specific role, reasoning, image and stop markers. It rejects audio inputs. Match the active GGUF template and tokenizer to the reference.
- The vision config has a 23-layer, 1024-wide vision transformer with 16 attention heads, a 20-pixel native patch size and a 2x2 adapter merge. The processor converts images to RGB, rescales by 1/255 and normalizes each channel with mean 0.5 and standard deviation 0.5. Match the reference processor's complete resizing, patch and token logic.
- The original checkpoint uses NVFP4/MXFP8. The local Q4_K_M GGUF uses its own tensor encodings, which must be inspected tensor by tensor. The official optional DSpark drafter is stored separately in mtp.safetensors, so its presence cannot be assumed in the local GGUF.
- Reference configurations and template:
  - https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json
  - https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json
  - https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/processor_config.json
  - https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja
  - https://huggingface.co/blog/inkling2mini
