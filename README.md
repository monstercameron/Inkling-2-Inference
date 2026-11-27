# Inkling Studio

Inkling Studio is a local inference server, web workspace, and native Windows desktop + system tray application for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It combines a custom Blackwell NVFP4/MXFP8 PyTorch + Triton inference engine with an OpenAI-compatible API, MCP client/server support, multi-image vision, built-in web search, local voice (STT/TTS/wake word), and a [GoWebComponents v8](https://github.com/monstercameron/GoWebComponents) WebAssembly frontend.

## Highlights

- **Native NVFP4 / MXFP8 Blackwell Engine**: Streams `thinkingmachines/Inkling-2-Mini` safetensors checkpoints directly into GPU memory via an 8 MiB host buffer (~18.2 GiB total weight footprint vs. ~49.3 GiB expanded) using hardware `scaled_mm` and custom Triton kernels.
- **GoWebComponents v8 Web & Native Windows Desktop + System Tray**:
  - Standalone GWC Web host (`bin/inkling-web.exe`) and native WebView2 desktop process with a Windows Notification Area tray icon (`bin/InklingStudio.exe`, minimize-to-tray, `--tray-only`, backend supervision).
  - Classic full-featured Inkling Studio web interface served directly by the backend and embedded in the GWC workspace.
- **LAN Serving Ready**: Defaults to serving on `0.0.0.0:8297` (Classic Studio / OpenAI API / MCP) and `0.0.0.0:8298` (GWC Web / Desktop host) with private-LAN origin validation and an optional Windows Defender Firewall helper (`allow_lan_firewall.ps1`).
- **Multi-Image Vision**: Attach, paste (`Ctrl+V`), or drag-and-drop up to 10 images per message alongside text, plus OpenAI `image_url` support on `/v1/chat/completions` and MCP `inkling_chat`.
- **Built-in Web Search & Fetch**: Zero-API-key DuckDuckGo web search (`ddgs`) by default, optional Tavily / Brave / SearXNG providers, SSRF-protected `web_fetch` page extraction, and a composer **Web Search** toggle.
- **Local Voice (STT, Multi-Engine TTS & Wake Word)**: Streaming Nemotron ASR, MagpieTTS / Kokoro / Qwen3-TTS voice switching (UI, REST, and MCP `voice_list` / `voice_set`), Silero VAD wake-word listening, and a 2-second post-word auto-send cooldown with visual countdown.
- **Agent Tools & Productivity**:
  - Isolated Playwright Edge browser panel with live view, DOM refs, and console inspection.
  - Read-only local filesystem tools (`fs_list_dir`, `fs_read_file`, `fs_find_files`).
  - Persistent local memory & preferences (`memory.json`).
  - 11 prebuilt offline applets + sandboxed live ```` ```applet ```` / ```` ```chart ```` iframes (offline Chart.js, Markdown tables, 64-language syntax highlighting).
  - Automatic context compaction, structured JSON (`json_object` / `json_schema`), OpenAI-compatible tool calling, and client-supplied skills.
- **OpenAI API, OpenCode & MCP**: Full `/v1/chat/completions` streaming (including `delta.reasoning_content`), preconfigured [`opencode.json`](opencode.json), and bidirectional MCP (`stdio` + Streamable `http` client, plus Streamable HTTP MCP server at `/mcp`).

---

## Quick Start

### 1. Python Environment

Use Windows ARM64 Python 3.12 (or a compatible CUDA Python environment) with NVIDIA CUDA drivers:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the `thinkingmachines/Inkling-2-Mini` safetensors checkpoint to a local folder (for example `~/models/Inkling-2-Mini`), then either:
- Set `INKLING_MODEL_PATH` in your environment, or
- Copy [`settings.example.json`](settings.example.json) to `settings.json` (gitignored) and set `load.model_path`, or
- Edit the checkpoint path in **Settings** after starting the app.

### 2. Start the Classic Web UI & API (`:8297`)

- **Windows (one click)**: Double-click `Start Inkling Studio.cmd` (or `Launch Inkling Studio.cmd`).
- **PowerShell**:
  ```powershell
  .\start.ps1                # starts backend and opens browser
  .\start.ps1 -NoBrowser     # headless start
  .\start.ps1 -NoBrowser -Load  # start and immediately load the model
  ```
- **Bash / sh**:
  ```bash
  ./start.sh --no-browser --load
  ```
- **Restart after server edits**: Double-click `Restart Inkling Studio.cmd` or run `.\restart.ps1 -NoBrowser`.
- **Terminal chat**: `.\.venv\Scripts\python.exe chat.py --load` (supports `--image path\to\image.png`).

### 3. Build & Run the GoWebComponents v8 Web & Desktop Tray App (`:8298`)

Requires Go 1.27+ (and Microsoft Edge WebView2 Runtime on Windows, preinstalled on Windows 11):

```powershell
# Builds gwc_assets/dist/app.wasm, bin/inkling-web.exe, and bin/InklingStudio.exe
go run ./tools/build -target all

# Run the native Windows Desktop + System Tray app
.\bin\InklingStudio.exe

# Or start minimized to the notification area tray
.\bin\InklingStudio.exe --tray-only

# Or run the standalone GWC web server only
.\bin\inkling-web.exe
```

To create Start Menu and Desktop shortcuts (with custom icon) for quick taskbar pinning:

```powershell
.\install_shortcut.ps1
```

---

## Android chat from another network

For home Wi-Fi, a configured Inkling Remote host can also run **Start Inkling Mobile LAN.cmd**. Install the laptop's public Inkling LAN development CA in Android’s CA certificate settings, verifying its SHA-256 fingerprint against the launcher output or transferring the certificate directly from the laptop. Open the HTTPS address printed by the launcher (port 8444), sign in with the phone code from the laptop setup page, and use Chrome’s **Add to Home screen → Install**. In the chat, tap **Microphone** to dictate a draft or **Wake word** to listen for “Computer” followed by a request. Allow microphone access and keep the chat open while listening.

Inkling Remote serves an Android Chrome home-screen chat app. Your Windows laptop runs inference and keeps the latest 20 exchanges in memory. Your Linux VPS provides the public HTTPS address through a restricted outbound SSH tunnel from the laptop.

1. From the repo root run `.\.venv\Scripts\python.exe remote\prepare.py --domain chat.example.com --ssh-host vps.example.com` with your own hostnames. This generates a dedicated SSH key, phone code, and public deployment bundle locally.
2. Run **Start Inkling Remote.cmd** for a loopback preview. Open the laptop setup page at `http://127.0.0.1:8299/` for the chat link and phone sign-in code. The default mode leaves the tunnel off.
3. When ready to publish, follow the generated **bin/inkling-vps/README.md** to configure SSH, DNS, and HTTPS on your VPS. Then stop the preview and run `& '.\Start Inkling Remote.cmd' --connect` from PowerShell. The connector checks the VPS host key and reconnects after network interruptions.
4. On Android, open your HTTPS hostname in Chrome, sign in with the phone code and choose **⋮ → Add to Home screen → Install**. Replies continue on the laptop if the phone disconnects.

Use `--connect --enable-startup` after deployment to reconnect after Windows sign-in. Use `--disable-startup` to remove the startup entry. Ending `inkling-remote.exe` in Task Manager closes the tunnel. Remote chat starts or reuses the inference backend when you send a message.

To rebuild or test from the repository root, run `go build -trimpath -o ./bin/inkling-remote.exe ./remote` or `go test ./remote`. Stop the remote executable before replacing it on Windows.

## LAN Access

By default, Inkling Studio listens on all network interfaces so phones, tablets, and other machines on your trusted private LAN can connect:

- **Classic Studio / OpenAI API / MCP**: `http://<YOUR-LAN-IP>:8297`
- **GoWebComponents Web UI**: `http://<YOUR-LAN-IP>:8298`

Live LAN URLs are shown in `/api/status`, `/_gwc/runtime`, the GWC **Control Deck** tab, and the Windows System Tray menu.

If Windows Defender Firewall blocks inbound connections from other devices on your LAN, run this once from an **Administrator** PowerShell prompt to open TCP `8297` and `8298` on `Private,Domain` profiles:

```powershell
.\allow_lan_firewall.ps1
```

To restrict Inkling Studio to localhost only:

```powershell
.\.venv\Scripts\python.exe launch.py --host 127.0.0.1
.\bin\inkling-web.exe -addr 127.0.0.1:8298
.\bin\InklingStudio.exe -lan-addr ""
```

> See [`SECURITY.md`](SECURITY.md) for the local/LAN trust model and notes on browser HTTPS requirements for remote microphone access.

---

## Configuration

Runtime configuration is saved to `settings.json` (gitignored; see [`settings.example.json`](settings.example.json) for all fields). Optional environment variables override default paths and bind settings:

| Variable | Description | Default |
| --- | --- | --- |
| `INKLING_MODEL_PATH` | Path to `Inkling-2-Mini` safetensors directory | `~/models/Inkling-2-Mini` |
| `INKLING_MODELS_DIR` | Base directory for optional local voice models | `~/models` |
| `INKLING_TTS_MODEL_PATH` | Optional local Qwen3-TTS model folder | `~/models/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| `INKLING_STT_MODEL_PATH` | Optional local Nemotron ASR `.gguf` file | `~/models/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.q8_0.gguf` |
| `INKLING_HOST` | Backend bind address | `0.0.0.0` |

---

## API & Integrations

### OpenAI-Compatible API (`/v1`)

Base URL: `http://127.0.0.1:8297/v1` · Model ID: `inkling-2-mini`

```powershell
$body = @{
  model = 'inkling-2-mini'
  messages = @(@{ role = 'user'; content = 'Say hello.' })
  max_tokens = 256
  reasoning_effort = 'none'
} | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8297/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

Supports `GET /v1/models`, `GET /v1/models/{model_id}`, and `POST /v1/chat/completions` with streaming (`delta.reasoning_content`), `stream_options.include_usage`, `reasoning_effort`, `response_format` (`text` / `json_object` / `json_schema`), `tools` / `tool_choice`, `skills`, context compaction overrides, and multi-image `image_url` inputs.

### OpenCode

Inkling Studio ships with [`opencode.json`](opencode.json) preconfigured for `inkling/inkling-2-mini` with interleaved `reasoning_content`, vision attachments, tool calls, and `none|low|medium|high|xhigh` reasoning variants.

### MCP (Model Context Protocol)

- **MCP Server**: Connect external MCP clients to `POST http://127.0.0.1:8297/mcp` (Streamable HTTP JSON-RPC 2.0). Exposes `inkling_status`, `inkling_chat` (with text and `images`), `voice_list`, `voice_set`, `web_search`, and `web_fetch`.
- **MCP Client**: Configure external `stdio` or Streamable `http` MCP servers under Settings → **MCP servers** (or `mcp_servers` in `settings.json`). Connected tools are exposed as `mcp_<server>__<tool>`.

### Key Management & Feature Endpoints

- **Model & Settings**: `GET /api/status`, `PUT /api/settings`, `POST /api/model/load`, `POST /api/model/unload`
- **Web Search**: `GET /api/search/tools`, `GET /api/search/status`, `POST /api/search/call`
- **Voice**: `GET /api/voice/status`, `GET /api/voice/tools`, `POST /api/voice/call`, `POST /api/voice/tts`, `POST /api/voice/stt`, `WS /api/voice/stt/realtime`, `WS /api/voice/wake`
- **Browser**: `GET /api/browser/tools`, `GET /api/browser/status`, `GET /api/browser/screenshot`, `POST /api/browser/action`, `POST /api/browser/close`
- **Memory & Files**: `GET/POST /api/memory`, `PUT/DELETE /api/memory/{id}`, `POST /api/fs/call`

---

## Diagnostics and service recovery

Studio stores operational events in `logs/diagnostics.db`, separately from prompt statistics and chat history. HTTP responses include `X-Request-ID` so agents can follow a request across the frontend, host, and backend. Disconnected browsers report local failures in their console.

| Level | Recorded operations |
| --- | --- |
| DEBUG | Successful reads, status polling and low-level voice activity |
| INFO | Service lifecycle, model loading and completed operations |
| WARNING | Rejected requests, unavailable optional features and automatic retry |
| ERROR | Failed workers, inference, tools, storage or recovery |

Set `INKLING_LOG_LEVEL` to the lowest severity to persist before starting Studio. The default is `DEBUG`. Recovery outcomes always go into the recovery ledger.

OpenCode's project configuration registers three local maintenance tools over MCP stdio. Other local agents can start the same server with `python -m inkling_server.maintenance stdio` from the repository.

- `inkling_log_query` filters events by time range, severity, component, event, route, status, process, error type, request ID or recovery ID. Sort by timestamp, duration, status, component, severity or ID. Results include source files, functions, line numbers, exception frames and diagnostic hints when available.
- `inkling_recover` accepts `restart` to clear the worker's runtime state or `restart_and_load` to retry the configured model in a fresh worker. Both interrupt active generation. A returned ID identifies the queued request. Pass that ID when retrying the same action.
- `inkling_recovery_status` reports the outcome, old and new worker PIDs, timestamps, and the health-check result. If a ready worker crashes, its supervisor attempts one automatic restart per minute. A second crash inside that window leaves the supervisor available for agent-directed recovery.

From PowerShell, inspect recent errors or request a restart and wait for verification.

```powershell
python -m inkling_server.maintenance logs --level ERROR --limit 20
python -m inkling_server.maintenance logs --route /v1/chat/completions --sort duration_ms
python -m inkling_server.maintenance recover --action restart --wait
python -m inkling_server.maintenance status
```

The Studio launcher and native hosts start the supervisor. An existing service launched directly with Uvicorn needs to be relaunched through Studio to enable recovery. Maintenance reads the local database and stays available while the worker is offline. The supervisor checks the replacement through the status API. Persistent code or checkpoint problems still require correcting the underlying cause.

Run `python -m benchmarks.gwc` from the repository to profile GWC rendering on demand. It benchmarks native markup, then builds both WASM apps and measures composer edits in isolated browsers with a 400-turn fixture. The command prints a request ID shared by three structured events.

- `render.benchmark` records time, bytes and allocations per render.
- `render.hotspot` records the twelve hottest source lines by inclusive CPU time across the native benchmark, plus the hottest sampled line in each remaining view file.
- `render.composer` records median browser input-to-DOM-commit time and conversation-storage reads during the edits.

Use `python -m inkling_server.maintenance logs --component frontend --event render.benchmark` to compare runs.

The event table keeps approximately 50,000 recent records. The recovery ledger persists across restarts. Diagnostics use route templates and exception frame locations and omit request and response bodies, authorization headers, transcripts, and query strings. To use another database path, set `INKLING_DIAGNOSTICS_DB` for the hosts, backend, and maintenance client.

## Development & Tests

```powershell
# Python test suites
.\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_voice tests.test_mcp tests.test_search tests.test_service_concurrency tests.test_compaction tests.test_browser tests.test_fs tests.test_memory tests.test_applet_presets tests.test_tool_protocol

# Blackwell NVFP4 / MXFP8 hardware matmul verification (requires CUDA GPU)
.\.venv\Scripts\python.exe -m unittest tests.test_quantized_matmul

# GoWebComponents build, vet, domain & host unit tests, and desktop smoke test
go run ./tools/build -target all
go vet ./internal/... ./cmd/... ./tools/...
go test -v ./internal/...
go run ./cmd/desktop --smoke-test
```

## Architecture

- **`inkling_server/`** (Python): FastAPI backend, custom Blackwell NVFP4/MXFP8 PyTorch + Triton inference engine, OpenAI `/v1` API, MCP client/server, Nemotron ASR / Silero VAD / MagpieTTS / Kokoro / Qwen3-TTS, DuckDuckGo/Tavily/Brave/SearXNG search, Playwright Edge browser session, local memory & read-only filesystem tools.
- **`internal/domain/`** (Pure Go): Domain models, chat/skill/tool rules, thread management, Markdown/GFM-table/SVG-chart parser, voice/barge-in/ducking state decisions, and PCM16/WakeGate DSP — zero DOM or UI dependencies.
- **`frontend/`** (GoWebComponents v8 WASM): Pure Go presentation views (`main.go`, `panels.go`, `markdown_view.go`) and thin browser transport adapters (`dom.go`, `chat_service.go`, `voice.go`) compiled to `gwc_assets/dist/app.wasm`.
- **`cmd/desktop/` & `cmd/web/`** (Go): Native Windows WebView2 Desktop + Notification Area System Tray client (`bin/InklingStudio.exe`) and standalone LAN web host (`bin/inkling-web.exe`).

## License

Licensed under the [MIT License](LICENSE).
