# AGENTS.md — Inkling Studio Repository Guidelines

## Versioning & Commit Policy (Semantic Versioning)

All commits and releases in this repository MUST follow **Semantic Versioning (SemVer 2.0.0)** (`MAJOR.MINOR.PATCH`) going forward:

1. **Maintain [`VERSION`](VERSION)** in the repository root as `MAJOR.MINOR.PATCH` (starting at `1.0.0`).
2. **Bump rules on every release commit**:
   - **PATCH (`X.Y.Z+1`)**: Bug fixes, security hardening, test updates, documentation edits, or internal refactors with no API or UX contract changes.
   - **MINOR (`X.Y+1.0`)**: Backwards-compatible new features, UI capabilities, tools, or endpoints.
   - **MAJOR (`X+1.0.0`)**: Breaking architectural, API, or configuration changes.
3. **Commit message format**: Include the SemVer version prefix and a Conventional Commit summary:
   - Examples:
     - `v1.0.1 — fix(voice): adjust wake gate hangover timing`
     - `v1.1.0 — feat(frontend): add multi-thread export`
     - `v2.0.0 — feat!: replace REST transport with streaming RPC`
4. **Annotated git tag**: After committing, create the matching annotated tag `git tag -a vX.Y.Z -m "vX.Y.Z — <summary>"` (verify existing tags with `git tag -l` before bumping).

## Language & Architecture Boundaries

- **Python + Golang only**: Do not add Node.js, npm, Vite, or custom JavaScript/TypeScript source files (`*.js`, `*.cjs`, `*.mjs`, `*.ts`). Go's standard `wasm_exec.js` is copied from `GOROOT` into the gitignored `gwc_assets/dist/` folder at build time.
- **Keep domain logic strictly separated from rendering**:
  - `internal/domain/`: Pure Go domain models, chat/tool/thread rules, Markdown/GFM-table/chart parsing, voice/barge-in decisions, and PCM16/WakeGate DSP. Must have **zero** `syscall/js`, DOM, or `GoWebComponents/v8/ui` imports and remain natively unit-testable via `go test ./internal/domain/...`.
  - `internal/e2e/`: Pure-Go Playwright (`github.com/mxschmitt/playwright-go`) browser E2E test framework (`harness.go`, `mock_backend.go`, `ui_test.go`) exercising the compiled GWC v8 WASM app through `internal/webhost`.
  - `frontend/`: GoWebComponents v8 WASM presentation views (`main.go`, `panels.go`, `markdown_view.go`) and thin browser I/O adapters (`dom.go`, `chat_service.go`, `voice.go`) that delegate business rules to `internal/domain`.
  - `cmd/desktop/` & `cmd/web/`: Native Windows WebView2 Desktop + System Tray client and standalone LAN web host.
  - `inkling_server/`: Python FastAPI + CUDA/Triton inference backend, OpenAI `/v1` API, MCP client/server, voice, search, memory, and browser automation.

## UI Styling: Design Tokens

- **All CSS uses the design tokens** in `gwc_assets/src/tokens.css`. See `docs/design-tokens.md`.
  - **Feature CSS** (`app.css`, `mobile.css`, anything new) uses semantic tokens only: `--bg`, `--surface*`, `--text*`, `--accent*`, `--line*`, status colors, and the `--text-*` / `--weight-*` / `--r-*` / `--space-*` / `--z-*` / `--t-*` scales.
  - **No raw values:** `tokens.css` is the only file with raw design values. Feature CSS has no raw colors, sizes, spacing, borders, shadows, filters, line heights, letter spacing, opacity, radii, large z-indexes or transition durations, and defines no custom properties of its own. Breakpoints are limited to 640/720/860/1100 px. Interactive elements get hover/press feedback from `.pressable` and lists animate in with `.stagger`. For a one-off transparency, use `color-mix(in srgb, var(--token) N%, transparent)`.
  - **Defining tokens:** themes are defined once with `light-dark()`. New colors go into `tokens.css` as a reference value plus a semantic token. Never reference `--ref-*` outside `tokens.css`.
  - **Enforced by** `go test ./internal/designtokens/`. Run it with the other checks.

## Security & Public-Repo Hygiene

- **Never commit secrets or machine-specific data**: Keep `settings.json`, `memory.json`, `.env*`, API keys, certificates, personal usernames, local machine paths, and real local LAN IPs out of tracked files and tests.
- **Preserve network & tool guards**: Keep private-LAN/loopback CSRF origin checks (`403` on foreign origins), `web_fetch` SSRF protection, and sandboxed `<iframe sandbox="allow-scripts">` isolation intact.
- **Do not modify or copy external model weight folders** referenced by the user's local `settings.json`.

## Testing & Code Coverage

- **Target ≥ 70% statement coverage** across unit-testable Go packages (`internal/...`, `frontend/internal/...`, `frontend/view/...`) and CPU-testable Python backend modules (`inkling_server/`).
- **Cover both good paths and negative paths**: Every new feature, handler, parser, or tool must ship with clear good-path unit tests plus negative/boundary/security-rejection tests (invalid inputs, malformed payloads, CSRF/origin rejection, SSRF blocks, timeout/error propagation, and atomic failure handling).
- **Do not regress coverage**: When modifying a package or module, keep statement coverage at or above **70%** (or improve it toward 70% for legacy packages still below the threshold). Measure Go coverage with `go test -cover ...` and Python coverage with `coverage` / `unittest`.

## Build & Verification

Before committing changes, run the relevant checks:

```powershell
# Rebuild GWC WASM, Web server, and Windows Desktop + System Tray app
go run ./tools/build -target all

# Go static analysis, unit tests (with coverage), Go Playwright E2E UI tests, and desktop smoke test
go vet ./internal/... ./cmd/... ./tools/... ./remote/...
go test -cover ./internal/domain/... ./internal/backend/... ./internal/webhost/... ./internal/l10n/... ./internal/remote/... ./internal/diagnostics/... ./internal/pyhost/... ./internal/designtokens/... ./frontend/view/... ./frontend/internal/...
go test -v -timeout 180s ./internal/e2e/...
go run ./cmd/desktop --smoke-test

# Python backend tests (good-path + negative/security suites)
.\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_voice tests.test_thinking_cues tests.test_extensions tests.test_tool_router tests.test_mcp tests.test_search tests.test_fs tests.test_memory tests.test_notes tests.test_math tests.test_prompt_stats tests.test_threads tests.test_applet_presets tests.test_applet_actions tests.test_diagnostics tests.test_core_modules tests.test_negative_paths tests.test_edge_cases tests.test_tool_protocol tests.test_service_concurrency tests.test_dflash2
```
