import asyncio
import ipaddress
import json
import os
import socket
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .errors import error_message
from .diagnostics import RequestDiagnostics, capture_application_logs, record
from .decision import DecisionRequest, DecisionService
from .extensions import FeaturePlugin, ModelAdapter, SkillDefinition, ToolGroup, registry
from .tool_router import format_routing_guidance, route_tools_with_decision
from .thinking_cues import ThinkingCueSelector
from .service import ModelService
from .settings import Settings
from .browser import BROWSER_TOOLS, BrowserSession
from .filesystem import FS_TOOLS, call_fs_tool
from .notifications import NOTIFY_TOOLS
from .applets import APPLET_TOOLS, call_applet_tool
from .applet_actions import AppletActionStore
from .applet_presets import APPLET_PRESETS, get_applet_preset, list_applet_presets
from .memory import MEMORY_TOOLS, MemoryStore
from .journal import JOURNAL_TOOLS, JournalStore
from .notepad import NOTEPAD_TOOLS, NotepadStore
from .prompt_stats import STATS_TOOLS, PromptStatsStore, PromptStatsTracker, extract_prompt_sample
from .threads import ThreadStore
from .math_engine import EQUATION_LIBRARY, MATH_TOOLS, call_math_tool, solve_equation
from .voice import VOICE_TOOLS, VoiceManager
from .web_search import SEARCH_TOOLS, SearchManager
from .wake import WakeEngineSession, vad_available
from .mcp_client import McpManager
from .mcp_server import handle_mcp_request
from .structured import validate_format
from .tool_protocol import normalize_message


capture_application_logs()
MODEL_ID = "inkling-2-mini"
service = ModelService()
decision_service = DecisionService()
browser = BrowserSession()
mcp_manager = McpManager()
memory_store = MemoryStore()
journal_store = JournalStore()
notepad_store = NotepadStore()
applet_action_store = AppletActionStore()
stats_store = PromptStatsStore()
thread_store = ThreadStore()
stats_tracker = PromptStatsTracker(
    stats_store,
    decision_service_getter=lambda: decision_service,
    is_llm_busy=lambda: bool(getattr(service, "is_busy", lambda: False)()),
)
voice_manager = VoiceManager(lambda: service.settings.voice)
thinking_cue_selector = ThinkingCueSelector()
search_manager = SearchManager(lambda: service.settings.search)
PLUGINS_DIR = Path(__file__).resolve().parent.parent / "plugins"


def _register_builtin_extensions() -> None:
    """Register Inkling Studio's built-in model adapter and tool groups in the universal registry."""
    if not registry.has_model(MODEL_ID):
        registry.register_model(
            ModelAdapter(
                id=MODEL_ID,
                label="Inkling 2 Mini (Blackwell NVFP4/MXFP8)",
                loader=ModelService._load_engine,
                owned_by="local",
                description="Native NVFP4/MXFP8 PyTorch + Triton inference engine for thinkingmachines/Inkling-2-Mini.",
                capabilities={
                    "vision": True,
                    "reasoning": True,
                    "tools": True,
                    "structured_json": True,
                    "streaming": True,
                },
                default=True,
                source="builtin",
            )
        )

    builtins: list[ToolGroup] = [
        ToolGroup(id="memory", label="Memory", tools=MEMORY_TOOLS, handler=memory_store.call_tool, description="Durable user preferences and profile notes.", source="builtin"),
        ToolGroup(id="journal", label="Journal", tools=JOURNAL_TOOLS, handler=journal_store.call_tool, description="Personal journal entries and reflections.", source="builtin"),
        ToolGroup(id="notepad", label="Notepad", tools=NOTEPAD_TOOLS, handler=notepad_store.call_tool, description="General scratchpads, lists, and reference notes.", source="builtin"),
        ToolGroup(id="stats", label="Prompt Stats", tools=STATS_TOOLS, handler=stats_tracker.call_tool, description="User mood, curiosity, urgency, and time-of-day trend analytics.", source="builtin"),
        ToolGroup(id="math", label="Code Math Engine", tools=MATH_TOOLS, handler=call_math_tool, description="Exact calculator, 25 equations, and isolated Python math sandbox.", source="builtin"),
        ToolGroup(id="fs", label="Local Filesystem", tools=FS_TOOLS, handler=call_fs_tool, description="Read-only local directory listing, search, and file reads.", laptop_only=True, source="builtin"),
        ToolGroup(id="search", label="Web Search", tools=SEARCH_TOOLS, handler=search_manager.call_tool, description="Live web search and SSRF-safe web_fetch.", source="builtin"),
        ToolGroup(id="applets", label="Applets & Actions", tools=APPLET_TOOLS, handler=lambda n, a: call_applet_tool(applet_action_store, n, a), description="Prebuilt interactive widgets and programmable local/LAN hardware actions.", source="builtin"),
        ToolGroup(id="notify", label="Notifications", tools=NOTIFY_TOOLS, handler=lambda n, a: {"ok": True, "client_handled": True, "name": n}, description="Client-scheduled thread reminders and alerts.", parallel_safe=False, source="builtin"),
        ToolGroup(id="browser", label="Browser", tools=BROWSER_TOOLS, handler=lambda n, a: browser.call("action", n, a), description="Playwright Edge interactive browser automation.", parallel_safe=False, laptop_only=True, source="builtin"),
        ToolGroup(id="voice", label="Voice Control", tools=VOICE_TOOLS, handler=lambda n, a: voice_manager.list_voices(engine=a.get("engine")) if n == "voice_list" else {"ok": True, **voice_manager.resolve_voice_change(engine=a.get("engine"), voice=a.get("voice"), speed=a.get("speed"))}, description="Inspect and switch local TTS engine, voice, and speed.", parallel_safe=False, source="builtin"),
    ]
    for grp in builtins:
        if registry.get_tool_group(grp.id) is None:
            registry.register_tool_group(grp)


_register_builtin_extensions()


@asynccontextmanager
async def lifespan(app: FastAPI):
    record("INFO", "backend", "service.starting", "Starting backend services.")
    stats_tracker.start()
    discovered = registry.discover_plugins(PLUGINS_DIR, fastapi_app=app)
    if discovered:
        record("INFO", "extensions", "plugins.loaded", f"Loaded {len(discovered)} drop-in plugin(s): {', '.join(discovered)}.")
    await registry.startup_features()
    if service.settings.mcp_servers:
        await mcp_manager.sync(service.settings.mcp_servers)
    yield
    await registry.shutdown_features()
    await stats_tracker.stop()
    thread_store.close()
    search_manager.close()
    await voice_manager.shutdown()
    await mcp_manager.shutdown()
    await decision_service.unload()
    await service.unload()
    await browser.shutdown()
    record("INFO", "backend", "service.stopped", "Backend services shut down.")


app = FastAPI(title="Inkling 2 Mini", lifespan=lifespan)

_GWC_NOCACHE_PATHS = frozenset(("/", "/index.html", "/app.css", "/app.wasm", "/wasm_exec.js"))
_V1_PREFLIGHT_HEADERS = [
    (b"access-control-allow-origin", b"*"),
    (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
    (b"access-control-allow-headers", b"Authorization, Content-Type, X-Requested-With"),
    (b"access-control-max-age", b"600"),
]


class _OpenAICorsAndCacheMiddleware:
    """Pure ASGI middleware (zero BaseHTTPMiddleware task-group/channel overhead on SSE streams)."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path.startswith("/v1/"):
            if scope.get("method") == "OPTIONS":
                await send({"type": "http.response.start", "status": 204, "headers": _V1_PREFLIGHT_HEADERS})
                await send({"type": "http.response.body", "body": b""})
                return

            async def send_v1(message):
                if message["type"] == "http.response.start":
                    headers = list(message.get("headers") or ())
                    if not any(k.lower() == b"access-control-allow-origin" for k, _ in headers):
                        headers.append((b"access-control-allow-origin", b"*"))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, send_v1)
            return

        if path in _GWC_NOCACHE_PATHS:
            async def send_gwc(message):
                if message["type"] == "http.response.start":
                    headers = [(k, v) for k, v in (message.get("headers") or ()) if k.lower() != b"cache-control"]
                    headers.append((b"cache-control", b"no-cache"))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, send_gwc)
            return

        await self.app(scope, receive, send)


app.add_middleware(_OpenAICorsAndCacheMiddleware)
app.add_middleware(RequestDiagnostics)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    identifier = request.scope.get("diagnostic_id", "")
    message = f"An unexpected server error interrupted the request. Look up request {identifier} in diagnostics."
    payload = {"detail": message}
    if request.url.path.startswith("/v1/"):
        payload = {"error": {"message": message, "type": "server_error", "param": None, "code": None}}
    return JSONResponse(status_code=500, content=payload, headers={"X-Request-ID": identifier})


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    request.scope["diagnostic_error"] = exc
    if not exc.detail and exc.__cause__ is not None:
        exc.detail = error_message(exc.__cause__)
    if exc.detail in ("Load the model before generating a response.", "Requests must originate from Inkling Studio (localhost or LAN).",
                      "Tool function names must be unique.", "The selected tool was not declared."):
        request.scope["diagnostic_reason"] = exc.detail
    if request.url.path.startswith("/v1/"):
        kind = "server_error" if exc.status_code >= 500 else "invalid_request_error"
        return JSONResponse(status_code=exc.status_code,
                            content={"error": {"message": str(exc.detail), "type": kind, "param": None, "code": None}})
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    request.scope["diagnostic_error"] = exc
    codes = sorted({item["type"] for item in exc.errors()})
    request.scope["diagnostic_reason"] = "Request validation failed (" + ", ".join(codes[:8]) + ")."
    if request.url.path.startswith("/v1/"):
        reasons = [f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}" for issue in exc.errors()[:5]]
        message = "Invalid request. " + ". ".join(reasons)
        return JSONResponse(status_code=400, content={"error": {"message": message, "type": "invalid_request_error",
                                                                 "param": None, "code": None}})
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    description: str | None = None
    parameters: dict[str, Any] | None = Field(default_factory=lambda: {"type": "object", "properties": {}})


class FunctionTool(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["function"]
    function: FunctionDefinition


class SkillInstructions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    instructions: str = Field(min_length=1, max_length=20000)


class NamedFunction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(min_length=1, max_length=128)


class NamedToolChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["function"]
    function: NamedFunction


VALID_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}


class DecisionRouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=256)
    tools: list[FunctionTool] = Field(min_length=1, max_length=254)
    required: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = MODEL_ID
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1, le=1048576)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=1048576)
    reasoning_effort: str | None = Field(default=None, pattern="^(none|minimal|low|medium|high|xhigh|max)$")
    reasoningEffort: str | None = Field(default=None, pattern="^(none|minimal|low|medium|high|xhigh|max)$")
    reasoning: dict[str, Any] | None = None
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    seed: int | None = Field(default=None, ge=-(2**63), le=2**64 - 1)
    n: int = Field(default=1, ge=1, le=1)
    tools: list[FunctionTool] | None = Field(default=None, max_length=256)
    tool_choice: Literal["auto", "none", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: bool | None = None
    skills: list[SkillInstructions] | None = Field(default=None, max_length=20)
    context_compaction: bool | None = None
    compaction_threshold: float | None = Field(default=None, ge=0.5, le=0.95)
    compaction_keep_turns: int | None = Field(default=None, ge=1, le=20)
    response_format: dict[str, Any] | None = None


class BrowserAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)


class McpToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class FsToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class MemoryToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class MemoryCreatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=1000)
    category: str = "preference"
    key: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=10)
    due_at: str | None = Field(default=None, max_length=64)
    done: bool = False


class MemoryUpdatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str | None = Field(default=None, min_length=1, max_length=1000)
    category: str | None = None
    key: str | None = Field(default=None, max_length=64)
    tags: list[str] | None = Field(default=None, max_length=10)
    due_at: str | None = Field(default=None, max_length=64)
    done: bool | None = None


class JournalCreatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=10000)
    title: str | None = Field(default=None, max_length=120)
    entry_date: str | None = Field(default=None, max_length=16)
    mood: str | None = Field(default=None, max_length=40)
    tags: list[str] = Field(default_factory=list, max_length=10)


class JournalUpdatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str | None = Field(default=None, min_length=1, max_length=10000)
    title: str | None = Field(default=None, max_length=120)
    entry_date: str | None = Field(default=None, max_length=16)
    mood: str | None = Field(default=None, max_length=40)
    tags: list[str] | None = Field(default=None, max_length=10)
    append: bool = False


class NotepadCreatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=20000)
    title: str | None = Field(default=None, max_length=120)
    key: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=10)
    pinned: bool = False
    append: bool = False


class NotepadUpdatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str | None = Field(default=None, min_length=1, max_length=20000)
    title: str | None = Field(default=None, max_length=120)
    key: str | None = Field(default=None, max_length=64)
    tags: list[str] | None = Field(default=None, max_length=10)
    pinned: bool | None = None
    append: bool = False


class AppletActionRunPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    payload: dict[str, Any] = Field(default_factory=dict)


class ThreadPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default="", max_length=128)
    title: str = Field(default="", max_length=500)
    title_custom: bool = False
    title_refined: bool = False
    archived: bool = False
    created_at: int = 0
    updated_at: int = 0
    messages: list[dict[str, Any]] = Field(default_factory=list, max_length=2000)


class ThreadSyncPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    threads: list[ThreadPayload] = Field(default_factory=list, max_length=500)
    deleted_ids: list[str] = Field(default_factory=list, max_length=500)
    since_rev: int = 0


class VoiceTtsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=12000)
    engine: Literal["magpie", "kokoro", "qwen3"] | None = None
    speaker: str | None = Field(default=None, max_length=64)
    language: str | None = Field(default=None, max_length=64)
    instruct: str | None = Field(default=None, max_length=500)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    raw_text: bool = False
    max_new_tokens: int = Field(default=1024, ge=64, le=4096)


class VoiceLoadTtsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: Literal["magpie", "kokoro", "qwen3"] | None = None


class OpenAiSpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "magpie"
    input: str = Field(min_length=1, max_length=12000)
    voice: str | None = Field(default=None, max_length=64)
    language: str | None = Field(default=None, max_length=64)
    instructions: str | None = Field(default=None, max_length=500)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)


class VoiceUnloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Literal["all", "stt", "tts", "magpie", "kokoro", "qwen3"] = "all"


class VoiceConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: Literal["magpie", "kokoro", "qwen3"] | None = None
    voice: str | None = Field(default=None, max_length=64)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    language: str | None = Field(default=None, max_length=64)
    instruct: str | None = Field(default=None, max_length=500)


class VoiceToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class VoiceThinkingCueRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompt: str = Field(default="", max_length=4000)
    history: list[str] = Field(default_factory=list, max_length=8)
    dialog_mode: bool = False
    recent: list[str] = Field(default_factory=list, max_length=16)


class SearchToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ModelLoadRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = Field(default=None, max_length=128)


class ExtensionToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    group: str | None = Field(default=None, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ExtensionSkillPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    instructions: str = Field(min_length=1, max_length=20000)
    description: str = Field(default="", max_length=500)
    group: str | None = Field(default=None, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=10000)
    modes: list[Literal["all", "dialog", "standard"]] = Field(default_factory=lambda: ["all"])
    enabled: bool = True


def api_error(error: Exception, status: int = 400):
    raise HTTPException(status_code=status, detail=error_message(error)) from error


_LAN_IP_CACHE: tuple[float, list[str]] = (0.0, [])


def _lan_ipv4_addresses() -> list[str]:
    global _LAN_IP_CACHE
    now = time.monotonic()
    if now - _LAN_IP_CACHE[0] < 30.0 and _LAN_IP_CACHE[1] is not None and _LAN_IP_CACHE[0] > 0.0:
        return list(_LAN_IP_CACHE[1])
    ips: list[str] = []
    seen: set[str] = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127.") and primary not in seen:
                seen.add(primary)
                ips.append(primary)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in seen:
                seen.add(ip)
                ips.append(ip)
    except OSError:
        pass
    _LAN_IP_CACHE = (now, ips)
    return list(ips)


def _is_local_or_lan_host(host: str) -> bool:
    h = (host or "").strip("[]").rstrip(".").lower()
    if not h:
        return False
    if h in ("localhost", "127.0.0.1", "::1") or h.endswith((".localhost", ".local")):
        return True
    try:
        addr = ipaddress.ip_address(h.split("%", 1)[0])
        if getattr(addr, "ipv4_mapped", None) is not None:
            addr = addr.ipv4_mapped
        # Allow loopback, RFC1918 private LAN, link-local, and Tailscale/CGNAT (100.64.0.0/10)
        return bool(addr.is_loopback or addr.is_private or addr.is_link_local)
    except ValueError:
        # Allow bare single-label LAN hostnames (e.g. "spark-pc") without dots
        return "." not in h and h.replace("-", "").isalnum()


def _is_allowed_origin(origin: str | None, request_host: str | None = None) -> bool:
    if not origin:
        return True
    parts = urlsplit(origin)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if not _is_local_or_lan_host(parts.hostname):
        return False
    port = parts.port or (443 if parts.scheme == "https" else 80)
    if request_host:
        req_netloc = request_host.strip().lower()
        orig_netloc = (parts.netloc or "").strip().lower()
        if orig_netloc == req_netloc:
            return True
    return port in (8297, 8298)


def _with_capabilities(data: dict[str, Any]) -> dict[str, Any]:
    data["decision"] = decision_service.status()
    data["mcp"] = mcp_manager.status()
    data["fs"] = {"available": True, "tool_count": len(FS_TOOLS)}
    data["notify"] = {"available": True, "tool_count": len(NOTIFY_TOOLS)}
    data["applets"] = {
        "available": True,
        "tool_count": len(APPLET_TOOLS),
        "preset_count": len(APPLET_PRESETS),
        "action_count": applet_action_store.count(),
    }
    data["memory"] = {"available": True, "tool_count": len(MEMORY_TOOLS), "item_count": memory_store.count()}
    data["journal"] = {"available": True, "tool_count": len(JOURNAL_TOOLS), "item_count": journal_store.count()}
    data["notepad"] = {"available": True, "tool_count": len(NOTEPAD_TOOLS), "item_count": notepad_store.count()}
    data["stats"] = stats_tracker.status()
    data["threads"] = {"available": True, "rev": thread_store.current_rev(), "count": thread_store.count()}
    data["math"] = {"available": True, "tool_count": len(MATH_TOOLS), "equation_count": len(EQUATION_LIBRARY)}
    data["voice"] = voice_manager.status()
    data["search"] = search_manager.status()
    data["extensions"] = registry.status()
    data["models"] = [m.to_metadata() for m in registry.list_models()]
    data["embedded_host"] = os.environ.get("INKLING_EMBEDDED_PYTHON") == "1"
    data["lan_urls"] = [f"http://{ip}:8297" for ip in _lan_ipv4_addresses()]
    return data


@app.get("/api/status")
async def status():
    return {"worker_pid": os.getpid(), **_with_capabilities(service.status())}


def check_local_origin(request: Request):
    origin = request.headers.get("origin")
    if not _is_allowed_origin(origin, request.headers.get("host")):
        raise HTTPException(status_code=403, detail="Requests must originate from Inkling Studio (localhost or LAN).")


class ClientDiagnostic(BaseModel):
    event: Literal["http.failed", "stream.failed", "voice.failed", "storage.failed", "window.error", "window.unhandledrejection"]
    source: Literal["dom.go", "main.go", "mobile_main.go", "voice.go"] | None = None
    line: int | None = Field(default=None, ge=0, le=100000)


@app.post("/api/diagnostics/client", status_code=204)
async def client_diagnostic(body: ClientDiagnostic, request: Request):
    check_local_origin(request)
    messages = {"http.failed": "Browser API request failed.", "stream.failed": "Browser chat stream failed.",
                "voice.failed": "Browser voice operation failed.", "storage.failed": "Browser local storage operation failed.",
                "window.error": "The browser reported an uncaught runtime error.",
                "window.unhandledrejection": "A browser promise rejected without an error handler."}
    record("ERROR", "frontend", body.event, messages[body.event],
           source=str(Path(__file__).resolve().parents[1] / "frontend" / body.source) if body.source else None,
           line=body.line, function=body.event,
           hint="Follow the request ID through the host and backend, then inspect the browser console.")
    return Response(status_code=204)


_BUILTIN_TOOL_NAMES = frozenset(
    entry["function"]["name"]
    for group in (MEMORY_TOOLS, JOURNAL_TOOLS, NOTEPAD_TOOLS, STATS_TOOLS, MATH_TOOLS,
                  FS_TOOLS, SEARCH_TOOLS, BROWSER_TOOLS, VOICE_TOOLS)
    for entry in group
) | frozenset({"browser_click_at", "browser_key", "browser_reload"})


def check_tool_request(request, name):
    check_local_origin(request)
    request.scope["diagnostic_tool"] = name if name in _BUILTIN_TOOL_NAMES else "unknown"


check_browser_origin = check_local_origin


@app.get("/api/browser/tools")
async def browser_tools():
    return {"tools": BROWSER_TOOLS}


@app.get("/api/fs/tools")
async def fs_tools():
    return {"tools": FS_TOOLS}


@app.get("/api/notify/tools")
async def notify_tools():
    return {"tools": NOTIFY_TOOLS}


@app.get("/api/applets/tools")
async def applet_tools():
    return {"tools": APPLET_TOOLS}


@app.post("/api/applets/call")
async def applet_call_route(call: MemoryToolCall, request: Request):
    check_local_origin(request)
    try:
        return await asyncio.to_thread(call_applet_tool, applet_action_store, call.name, call.arguments)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/applets/actions")
async def applet_actions_list_route(include_code: bool = False):
    items = applet_action_store.list_actions(include_code=include_code)
    return {"actions": items, "count": len(items)}


@app.post("/api/applets/actions/{action_name}/run")
async def applet_action_run_route(action_name: str, body: AppletActionRunPayload, request: Request):
    check_local_origin(request)
    try:
        return await asyncio.to_thread(applet_action_store.run_action, action_name, body.payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.delete("/api/applets/actions/{action_name}")
async def applet_action_delete_route(action_name: str, request: Request):
    check_local_origin(request)
    try:
        removed = applet_action_store.delete_action(action_name)
        return {"ok": True, "deleted": True, "action": removed}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/applets/presets")
async def applet_presets():
    return {"presets": list_applet_presets(include_html=True)}


@app.get("/api/applets/presets/{preset_id}")
@app.get("/api/applets/preset/{preset_id}")
async def applet_preset_detail(preset_id: str):
    try:
        return get_applet_preset(preset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/memory")
async def memory_list_route(category: str | None = None, query: str | None = None, include_done: bool = True, limit: int = 100):
    items = memory_store.list_items(category=category, query=query, include_done=include_done, limit=limit)
    return {"items": items, "count": len(items), "summary": memory_store.format_summary()}


@app.post("/api/memory")
async def memory_create_route(payload: MemoryCreatePayload, request: Request):
    check_local_origin(request)
    try:
        item, created = memory_store.save_item(
            content=payload.content,
            category=payload.category,
            key=payload.key,
            tags=payload.tags,
            due_at=payload.due_at,
            done=payload.done,
        )
        return {"item": item, "created": created, "summary": memory_store.format_summary()}
    except Exception as exc:
        api_error(exc)


@app.put("/api/memory/{item_id}")
async def memory_update_route(item_id: str, payload: MemoryUpdatePayload, request: Request):
    check_local_origin(request)
    try:
        item, _ = memory_store.save_item(
            item_id=item_id,
            content=payload.content,
            category=payload.category,
            key=payload.key,
            tags=payload.tags,
            due_at=payload.due_at,
            done=payload.done,
        )
        return {"item": item, "summary": memory_store.format_summary()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.delete("/api/memory/{item_id}")
async def memory_delete_route(item_id: str, request: Request):
    check_local_origin(request)
    try:
        removed = memory_store.delete_item(item_id=item_id)
        return {"deleted": True, "item": removed, "summary": memory_store.format_summary()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/memory/tools")
async def memory_tools_route():
    return {"tools": MEMORY_TOOLS}


@app.post("/api/memory/call")
async def memory_call_route(call: MemoryToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await asyncio.to_thread(memory_store.call_tool, call.name, call.arguments)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/journal")
async def journal_list_route(
    query: str | None = None,
    tag: str | None = None,
    mood: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 50,
):
    try:
        entries = journal_store.list_entries(
            query=query,
            tag=tag,
            mood=mood,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )
        return {"entries": entries, "count": len(entries)}
    except Exception as exc:
        api_error(exc)


@app.post("/api/journal")
async def journal_create_route(payload: JournalCreatePayload, request: Request):
    check_local_origin(request)
    try:
        entry, created = journal_store.save_entry(
            content=payload.content,
            title=payload.title,
            entry_date=payload.entry_date,
            mood=payload.mood,
            tags=payload.tags,
        )
        return {"entry": entry, "created": created}
    except Exception as exc:
        api_error(exc)


@app.put("/api/journal/{entry_id}")
async def journal_update_route(entry_id: str, payload: JournalUpdatePayload, request: Request):
    check_local_origin(request)
    try:
        entry, _ = journal_store.save_entry(
            entry_id=entry_id,
            content=payload.content,
            title=payload.title,
            entry_date=payload.entry_date,
            mood=payload.mood,
            tags=payload.tags,
            append=payload.append,
        )
        return {"entry": entry}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.delete("/api/journal/{entry_id}")
async def journal_delete_route(entry_id: str, request: Request):
    check_local_origin(request)
    try:
        removed = journal_store.delete_entry(entry_id)
        return {"deleted": True, "entry": removed}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/journal/tools")
async def journal_tools_route():
    return {"tools": JOURNAL_TOOLS}


@app.post("/api/journal/call")
async def journal_call_route(call: MemoryToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await asyncio.to_thread(journal_store.call_tool, call.name, call.arguments)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/notepad")
async def notepad_list_route(
    query: str | None = None,
    tag: str | None = None,
    pinned_only: bool = False,
    limit: int = 50,
):
    notes = notepad_store.list_notes(query=query, tag=tag, pinned_only=pinned_only, limit=limit)
    return {"notes": notes, "count": len(notes)}


@app.post("/api/notepad")
async def notepad_create_route(payload: NotepadCreatePayload, request: Request):
    check_local_origin(request)
    try:
        note, created = notepad_store.save_note(
            content=payload.content,
            title=payload.title,
            key=payload.key,
            tags=payload.tags,
            pinned=payload.pinned,
            append=payload.append,
        )
        return {"note": note, "created": created}
    except Exception as exc:
        api_error(exc)


@app.put("/api/notepad/{note_id}")
async def notepad_update_route(note_id: str, payload: NotepadUpdatePayload, request: Request):
    check_local_origin(request)
    try:
        note, _ = notepad_store.save_note(
            note_id=note_id,
            content=payload.content,
            title=payload.title,
            key=payload.key,
            tags=payload.tags,
            pinned=payload.pinned,
            append=payload.append,
        )
        return {"note": note}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.delete("/api/notepad/{note_id}")
async def notepad_delete_route(note_id: str, request: Request):
    check_local_origin(request)
    try:
        removed = notepad_store.delete_note(note_id=note_id)
        return {"deleted": True, "note": removed}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/notepad/tools")
async def notepad_tools_route():
    return {"tools": NOTEPAD_TOOLS}


@app.post("/api/notepad/call")
async def notepad_call_route(call: MemoryToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await asyncio.to_thread(notepad_store.call_tool, call.name, call.arguments)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/stats/tools")
async def stats_tools_route():
    return {"tools": STATS_TOOLS}


@app.get("/api/stats/trends")
async def stats_trends_route(
    window: str = "7d",
    granularity: str = "daily",
    include_hour_of_day: bool = True,
    recent_limit: int = 15,
):
    data = await asyncio.to_thread(
        stats_store.query_trends,
        window=window,
        granularity=granularity,
        include_hour_of_day=include_hour_of_day,
        recent_limit=recent_limit,
    )
    data["tracker"] = stats_tracker.status()
    return data


@app.post("/api/stats/call")
async def stats_call_route(call: MemoryToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await asyncio.to_thread(stats_tracker.call_tool, call.name, call.arguments)
    except Exception as exc:
        api_error(exc)


@app.delete("/api/stats")
async def stats_clear_route(request: Request):
    check_local_origin(request)
    cleared = await asyncio.to_thread(stats_store.clear)
    return {"ok": True, "cleared": cleared}


@app.get("/api/threads")
async def threads_list_route(since_rev: int = 0):
    try:
        return await asyncio.to_thread(thread_store.list_threads, since_rev=since_rev)
    except Exception as exc:
        api_error(exc)


@app.post("/api/threads/sync")
async def threads_sync_route(payload: ThreadSyncPayload, request: Request):
    check_local_origin(request)
    try:
        raw_threads = [t.model_dump() for t in payload.threads]
        return await asyncio.to_thread(
            thread_store.sync_batch,
            raw_threads,
            payload.deleted_ids,
            since_rev=payload.since_rev,
        )
    except Exception as exc:
        api_error(exc)


@app.put("/api/threads/{thread_id}")
async def threads_upsert_route(thread_id: str, payload: ThreadPayload, request: Request):
    check_local_origin(request)
    try:
        return await asyncio.to_thread(
            thread_store.upsert_thread,
            payload.model_dump(),
            thread_id=thread_id,
        )
    except Exception as exc:
        api_error(exc)


@app.delete("/api/threads/{thread_id}")
async def threads_delete_route(thread_id: str, request: Request, deleted_at: int | None = None):
    check_local_origin(request)
    try:
        return await asyncio.to_thread(
            thread_store.delete_thread,
            thread_id,
            deleted_at_ms=deleted_at,
        )
    except Exception as exc:
        api_error(exc)


@app.get("/api/math/tools")
async def math_tools_route():
    return {"tools": MATH_TOOLS}


@app.get("/api/math/equations")
async def math_equations_route():
    return solve_equation(list_all=True)


@app.post("/api/math/call")
async def math_call_route(call: MemoryToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await asyncio.to_thread(call_math_tool, call.name, call.arguments)
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.post("/api/fs/call")
async def fs_call(call: FsToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await asyncio.to_thread(call_fs_tool, call.name, call.arguments)
    except Exception as exc:
        api_error(exc)


@app.get("/api/search/status")
async def search_status_route():
    return search_manager.status()


@app.get("/api/search/tools")
async def search_tools_route():
    st = search_manager.status()
    return {"tools": SEARCH_TOOLS if st["available"] else []}


@app.post("/api/search/call")
async def search_call_route(call: SearchToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await search_manager.call_tool(call.name, call.arguments)
    except Exception as exc:
        api_error(exc)


@app.get("/api/browser/status")
async def browser_status():
    try:
        return await browser.call("status")
    except Exception as exc:
        api_error(exc)


@app.get("/api/browser/screenshot")
async def browser_screenshot():
    try:
        data = await browser.call("screenshot")
        if data is None:
            return Response(status_code=204)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        api_error(exc)


@app.post("/api/browser/action")
async def browser_action(action: BrowserAction, request: Request):
    check_tool_request(request, action.name)
    try:
        result = await browser.call("action", action.name, action.arguments)
        # Browser JavaScript results can include values JSON cannot represent; serialize once directly.
        return Response(content=json.dumps(result, ensure_ascii=False, default=str), media_type="application/json")
    except Exception as exc:
        api_error(exc)


@app.post("/api/browser/close")
async def browser_close(request: Request):
    check_local_origin(request)
    try:
        return await browser.call("close")
    except Exception as exc:
        api_error(exc)


@app.put("/api/settings")
async def settings(settings: Settings, request: Request):
    check_local_origin(request)
    try:
        previous_mcp = [s.model_dump() for s in service.settings.mcp_servers]
        result = await service.update_settings(settings)
        if [s.model_dump() for s in settings.mcp_servers] != previous_mcp:
            await mcp_manager.sync(settings.mcp_servers)
        return _with_capabilities(result)
    except Exception as exc:
        api_error(exc)


@app.get("/api/mcp/status")
async def mcp_status():
    return mcp_manager.status()


@app.get("/api/mcp/tools")
async def mcp_tools():
    return {"tools": mcp_manager.openai_tools()}


@app.post("/api/mcp/refresh")
async def mcp_refresh(request: Request):
    check_local_origin(request)
    try:
        await mcp_manager.sync(service.settings.mcp_servers)
        return mcp_manager.status()
    except Exception as exc:
        api_error(exc)


@app.post("/api/mcp/call")
async def mcp_call(call: McpToolCall, request: Request):
    check_local_origin(request)
    try:
        result = await mcp_manager.call_tool(call.name, call.arguments)
        return Response(content=json.dumps(result, ensure_ascii=False, default=str), media_type="application/json")
    except Exception as exc:
        api_error(exc)


@app.post("/mcp")
async def mcp_server_endpoint(request: Request):
    check_local_origin(request)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
    if isinstance(body, list):
        if not body:
            return JSONResponse(status_code=400, content={"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
        replies = []
        for item in body:
            reply = await handle_mcp_request(item, service, voice_manager, search_manager, decision_service)
            if reply is not None:
                replies.append(reply)
        if not replies:
            return Response(status_code=202)
        return JSONResponse(content=replies)
    reply = await handle_mcp_request(body, service, voice_manager, search_manager, decision_service)
    if reply is None:
        return Response(status_code=202)
    return JSONResponse(content=reply)


@app.get("/api/decision/status")
async def decision_status():
    return decision_service.status()


@app.post("/v1/systemone")
async def systemone(body: DecisionRequest, request: Request):
    check_local_origin(request)
    try:
        payload = body.model_dump(exclude_none=True)
        if isinstance(decision_service, DecisionService):
            return await decision_service.decide_validated(payload)
        return await decision_service.decide(payload)
    except ValueError as exc:
        api_error(exc)
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/decision/load")
async def decision_load(request: Request):
    check_local_origin(request)
    try:
        return await decision_service.warm()
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/decision/route")
async def decision_route(body: DecisionRouteRequest, request: Request):
    check_local_origin(request)
    try:
        tools = [t.model_dump(exclude_none=True) for t in body.tools]
        decision = await route_tools_with_decision(
            decision_service,
            body.messages,
            tools,
            required=body.required,
        )
        return {
            "ok": True,
            **decision.to_metadata(),
            "scores": {k: round(v, 4) for k, v in decision.scores.items()},
        }
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/decision/unload")
async def decision_unload(request: Request):
    check_local_origin(request)
    await decision_service.unload()
    return decision_service.status()


@app.post("/api/model/load")
async def load(request: Request, payload: ModelLoadRequest | None = None):
    check_local_origin(request)
    try:
        model_id = payload.model if payload is not None else None
        loaded = await (service.load(model_id=model_id) if model_id is not None else service.load())
        if service.settings.generation.tool_routing:
            decision_service.start_background_warm()
        return _with_capabilities(loaded)
    except Exception as exc:
        api_error(exc)


@app.get("/api/extensions/catalog")
async def extensions_catalog():
    return {
        "ok": True,
        "status": registry.status(),
        **registry.catalog(),
    }


@app.get("/api/extensions/tools")
async def extensions_tools(include_builtin: bool = False, remote: bool = False):
    tools = registry.list_tools(
        include_builtin=include_builtin,
        include_laptop_only=not remote,
    )
    groups = [
        g.to_metadata()
        for g in registry.list_tool_groups(include_builtin=include_builtin, enabled_only=True)
        if (not remote or not g.laptop_only)
    ]
    return {"tools": tools, "groups": groups}


@app.post("/api/extensions/call")
async def extensions_call(call: ExtensionToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await registry.call_tool(call.name, call.arguments, group_id=call.group)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/extensions/groups/{group_id}/tools")
async def extensions_group_tools(group_id: str):
    grp = registry.get_tool_group(group_id)
    if grp is None or not grp.enabled:
        raise HTTPException(status_code=404, detail=f"Unknown tool group: {group_id}")
    return {"group": grp.to_metadata(), "tools": grp.tools}


@app.post("/api/extensions/groups/{group_id}/call")
async def extensions_group_call(group_id: str, call: ExtensionToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        return await registry.call_tool(call.name, call.arguments, group_id=group_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        api_error(exc)


@app.get("/api/extensions/skills")
async def extensions_skills_list():
    return {"skills": [s.to_dict() for s in registry.list_skills(enabled_only=False)]}


@app.post("/api/extensions/skills")
async def extensions_skills_register(payload: ExtensionSkillPayload, request: Request):
    check_local_origin(request)
    try:
        skill = registry.register_skill(
            SkillDefinition(
                name=payload.name,
                instructions=payload.instructions,
                description=payload.description,
                group=payload.group,
                system_prompt=payload.system_prompt,
                modes=tuple(payload.modes or ("all",)),
                enabled=payload.enabled,
                source="runtime",
            )
        )
        return {"ok": True, "skill": skill.to_dict()}
    except Exception as exc:
        api_error(exc)


@app.delete("/api/extensions/skills/{name}")
async def extensions_skills_delete(name: str, request: Request):
    check_local_origin(request)
    if not registry.unregister_skill(name):
        raise HTTPException(status_code=404, detail=f"Unknown skill: {name}")
    return {"ok": True, "deleted": name}


@app.get("/api/extensions/models")
async def extensions_models_list():
    return {
        "active_model": getattr(service, "active_model_id", None) or registry.default_model_id(),
        "default_model": registry.default_model_id(),
        "models": [m.to_metadata() for m in registry.list_models()],
    }


@app.post("/api/model/unload")
async def unload(request: Request):
    check_local_origin(request)
    try:
        return _with_capabilities(await service.unload())
    except Exception as exc:
        api_error(exc)


@app.get("/api/voice/status")
async def voice_status():
    return voice_manager.status()


@app.get("/api/voice/voices")
async def voice_voices(engine: str | None = None):
    try:
        return voice_manager.list_voices(engine=engine)
    except Exception as exc:
        api_error(exc)


@app.put("/api/voice/config")
async def voice_config_update(payload: VoiceConfigUpdateRequest, request: Request):
    check_local_origin(request)
    try:
        resolved = voice_manager.resolve_voice_change(
            engine=payload.engine,
            voice=payload.voice,
            speed=payload.speed,
            language=payload.language,
            instruct=payload.instruct,
        )
        next_settings = Settings(
            load=service.settings.load,
            generation=service.settings.generation,
            mcp_servers=service.settings.mcp_servers,
            voice=resolved["voice_settings"],
            search=service.settings.search,
        )
        await service.update_settings(next_settings)
        return {
            "ok": True,
            "active_engine": resolved["active_engine"],
            "active_voice": resolved["active_voice"],
            "active_speed": resolved["active_speed"],
            "voice": voice_manager.status(),
            "settings": service.settings.voice.model_dump(),
        }
    except Exception as exc:
        api_error(exc)


@app.get("/api/voice/tools")
async def voice_tools_route():
    return {"tools": VOICE_TOOLS}


@app.post("/api/voice/call")
async def voice_call_route(call: VoiceToolCall, request: Request):
    check_tool_request(request, call.name)
    try:
        if call.name == "voice_list":
            data = voice_manager.list_voices(engine=call.arguments.get("engine"))
            return {"ok": True, **data}
        if call.name == "voice_set":
            resolved = voice_manager.resolve_voice_change(
                engine=call.arguments.get("engine"),
                voice=call.arguments.get("voice"),
                speed=call.arguments.get("speed"),
                language=call.arguments.get("language"),
                instruct=call.arguments.get("instruct"),
            )
            next_settings = Settings(
                load=service.settings.load,
                generation=service.settings.generation,
                mcp_servers=service.settings.mcp_servers,
                voice=resolved["voice_settings"],
                search=service.settings.search,
            )
            await service.update_settings(next_settings)
            return {
                "ok": True,
                "active_engine": resolved["active_engine"],
                "active_voice": resolved["active_voice"],
                "active_speed": resolved["active_speed"],
                "voice_status": voice_manager.status(),
                "voice_settings": service.settings.voice.model_dump(),
            }
        raise ValueError(f"Unknown voice tool: {call.name}")
    except Exception as exc:
        api_error(exc)


@app.post("/api/voice/stt/load")
async def voice_stt_load(request: Request):
    check_local_origin(request)
    try:
        await voice_manager.ensure_stt()
        return voice_manager.status()
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/voice/tts/load")
async def voice_tts_load(request: Request, payload: VoiceLoadTtsRequest | None = None):
    check_local_origin(request)
    try:
        await voice_manager.ensure_tts(payload.engine if payload else None)
        return voice_manager.status()
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/voice/unload")
async def voice_unload(request: Request, payload: VoiceUnloadRequest | None = None):
    check_local_origin(request)
    try:
        return await voice_manager.unload(payload.target if payload else "all")
    except Exception as exc:
        api_error(exc)


@app.post("/api/voice/stt")
async def voice_stt(
    request: Request,
    file: UploadFile | None = File(default=None),
    punctuation: bool = Form(default=True),
):
    check_local_origin(request)
    try:
        raw = await file.read() if file is not None else await request.body()
        return await voice_manager.transcribe(raw, punctuation=punctuation)
    except ValueError as exc:
        api_error(exc, status=400)
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/voice/tts")
async def voice_tts(payload: VoiceTtsRequest, request: Request):
    check_local_origin(request)
    try:
        wav_bytes, meta = await voice_manager.synthesize(
            payload.text,
            engine=payload.engine,
            speaker=payload.speaker,
            language=payload.language,
            instruct=payload.instruct,
            speed=payload.speed,
            raw_text=payload.raw_text,
            max_new_tokens=payload.max_new_tokens,
        )
        headers = {"Cache-Control": "no-store", **{k: v for k, v in meta.items() if v}}
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
    except ValueError as exc:
        api_error(exc, status=400)
    except Exception as exc:
        api_error(exc, status=503)


@app.post("/api/voice/thinking-cue")
async def voice_thinking_cue(payload: VoiceThinkingCueRequest, request: Request):
    check_local_origin(request)
    try:
        cue = await thinking_cue_selector.pick(
            decision_service,
            payload.prompt,
            history=payload.history,
            dialog_mode=payload.dialog_mode,
            recent_lines=payload.recent,
        )
        return cue.to_dict()
    except Exception as exc:
        api_error(exc, status=503)


@app.websocket("/api/voice/stt/realtime")
async def voice_stt_realtime(websocket: WebSocket):
    if not _is_allowed_origin(websocket.headers.get("origin"), websocket.headers.get("host")):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        base_url = await voice_manager.ensure_stt()
    except Exception as exc:
        record("ERROR", "voice", "stt.start_failed", "Speech recognition could not start.", error=exc)
        await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        await websocket.close(code=1011)
        return

    ws_url = base_url.replace("http://", "ws://", 1) + "/v1/audio/transcriptions/realtime"
    try:
        import websockets

        async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as upstream:
            async def client_to_upstream():
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if msg.get("bytes") is not None:
                            await upstream.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await upstream.send(msg["text"])
                except WebSocketDisconnect:
                    pass
                except Exception as exc:
                    record("WARNING", "voice", "relay.interrupted", "Could not forward microphone data.", error=exc)

            async def upstream_to_client():
                try:
                    async for msg in upstream:
                        if isinstance(msg, bytes):
                            await websocket.send_bytes(msg)
                        else:
                            await websocket.send_text(msg)
                except Exception as exc:
                    record("WARNING", "voice", "relay.interrupted", "Could not forward recognition results.", error=exc)

            t1 = asyncio.create_task(client_to_upstream())
            t2 = asyncio.create_task(upstream_to_client())
            _, pending = await asyncio.wait([t1, t2], return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(t1, t2, return_exceptions=True)
    except Exception as exc:
        record("ERROR", "voice", "session.failed", "Speech recognition relay failed.", error=exc)
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.websocket("/api/voice/wake")
async def voice_wake_ws(websocket: WebSocket):
    if not _is_allowed_origin(websocket.headers.get("origin"), websocket.headers.get("host")):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    if not vad_available():
        await websocket.send_text(json.dumps({"type": "error", "message": "Silero VAD ONNX model is unavailable."}))
        await websocket.close(code=1011)
        return

    cfg = service.settings.voice
    session = WakeEngineSession(
        lambda wav: voice_manager.transcribe(wav, punctuation=True),
        wake_word=cfg.wake_word,
        vad_threshold=cfg.wake_sensitivity,
    )
    await websocket.send_text(
        json.dumps(
            {
                "type": "wake.ready",
                "wake_word": session.wake_word,
                "vad_threshold": session.vad_threshold,
            }
        )
    )
    record("INFO", "voice", "wake.connected", "Wake-word client connected.")

    async def _prewarm_stt():
        try:
            await asyncio.sleep(0.25)
            st = voice_manager.status()
            if st["stt"]["available"] and st["stt"]["state"] == "unloaded":
                await voice_manager.ensure_stt()
                record("DEBUG", "voice", "stt.ready", "Speech recognition is warm.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            record("WARNING", "voice", "stt.prewarm_failed", "Speech recognition warmup failed.", error=exc)

    prewarm_task = asyncio.create_task(_prewarm_stt())
    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=1.0)
            except asyncio.TimeoutError:
                timeout_evt = await session.check_timeout()
                if timeout_evt is not None:
                    await websocket.send_text(json.dumps(timeout_evt))
                continue

            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                events = await session.process_pcm16(msg["bytes"])
                for evt in events:
                    if evt.get("type") in ("wake.detected", "wake.command", "wake.ignored"):
                        record("DEBUG", "voice", evt["type"], "Wake-word detector changed state.")
                    await websocket.send_text(json.dumps(evt))
            elif msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except Exception:
                    continue
                kind = data.get("type")
                if kind == "wake.config":
                    session.configure(
                        wake_word=data.get("wake_word"),
                        vad_threshold=data.get("vad_threshold"),
                    )
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "wake.configured",
                                "wake_word": session.wake_word,
                                "vad_threshold": session.vad_threshold,
                            }
                        )
                    )
                elif kind == "gate.silence":
                    events = await session.flush_gate_silence()
                    for evt in events:
                        await websocket.send_text(json.dumps(evt))
                elif kind == "wake.cancel_followup":
                    evt = session.cancel_followup()
                    await websocket.send_text(json.dumps(evt))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        record("ERROR", "voice", "session.failed", "Wake-word session failed.", error=exc)
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        except Exception:
            pass
    finally:
        prewarm_task.cancel()
        try:
            await websocket.close()
        except Exception:
            pass


@app.post("/v1/audio/transcriptions")
async def openai_audio_transcriptions(
    file: UploadFile = File(...),
    automatic_punctuation: str = Form(default="true"),
):
    try:
        raw = await file.read()
        punct = automatic_punctuation.strip().lower() not in ("false", "0", "no")
        result = await voice_manager.transcribe(raw, punctuation=punct)
        return {"text": result["text"]}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/audio/speech")
async def openai_audio_speech(payload: OpenAiSpeechRequest):
    try:
        engine = payload.model if payload.model in ("magpie", "kokoro", "qwen3") else None
        wav_bytes, meta = await voice_manager.synthesize(
            payload.input,
            engine=engine,
            speaker=payload.voice,
            language=payload.language,
            instruct=payload.instructions,
            speed=payload.speed,
            raw_text=True,
        )
        headers = {"Cache-Control": "no-store", **{k: v for k, v in meta.items() if v}}
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/v1/models")
async def models():
    adapters = registry.list_models()
    data = [m.to_openai_model() for m in adapters] if adapters else [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}]
    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id}")
async def model_detail(model_id: str):
    adapter = registry.get_model(model_id)
    if adapter is not None:
        return adapter.to_openai_model()
    if model_id != MODEL_ID:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}")
    return {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}


@app.post("/v1/chat/completions")
async def chat(request: ChatRequest):
    if request.model != MODEL_ID and not registry.has_model(request.model):
        raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")
    if service.state != "loaded":
        raise HTTPException(status_code=409, detail="Load the model before generating a response.")
    response_model_id = request.model
    options = service.settings.generation.model_dump()
    options.pop("system_prompt", None)
    tool_routing_enabled = bool(options.pop("tool_routing", True))
    stats_tracking_enabled = bool(options.pop("stats_tracking", True))
    options.update(request.model_dump(exclude_none=True, include={"temperature", "top_p", "max_tokens", "reasoning_effort", "context_compaction", "compaction_threshold", "compaction_keep_turns"}))
    if request.reasoning_effort is None:
        if request.reasoningEffort is not None:
            options["reasoning_effort"] = request.reasoningEffort
        elif isinstance(request.reasoning, dict):
            effort = request.reasoning.get("effort")
            if isinstance(effort, str) and effort in VALID_REASONING_EFFORTS:
                options["reasoning_effort"] = effort
    if request.max_completion_tokens is not None:
        options["max_tokens"] = request.max_completion_tokens
    response_format = request.response_format
    if response_format is None:
        mode = options.pop("response_format")
        schema_text = options.pop("json_schema")
        if mode == "text":
            options["response_format"] = {"type": "text"}
        else:
            response_format = {"type": mode}
            if mode == "json_schema":
                response_format["json_schema"] = {"name": "response", "schema": json.loads(schema_text)}
            try:
                options["response_format"] = validate_format(response_format)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        options.pop("json_schema", None)
        try:
            options["response_format"] = validate_format(response_format)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    tools = [tool.model_dump(exclude_none=True) for tool in (request.tools or [])]
    for tool in tools:
        tool["function"].setdefault("parameters", {"type": "object", "properties": {}})
    names = [tool["function"]["name"] for tool in tools]
    if len(names) != len(set(names)):
        raise HTTPException(status_code=400, detail="Tool function names must be unique.")
    required = request.tool_choice == "required" or isinstance(request.tool_choice, NamedToolChoice)
    if required and not tools:
        raise HTTPException(status_code=400, detail="A required tool choice needs at least one tool.")
    if isinstance(request.tool_choice, NamedToolChoice):
        name = request.tool_choice.function.name
        if name not in names:
            raise HTTPException(status_code=400, detail="The selected tool was not declared.")
        tools = [tool for tool in tools if tool["function"]["name"] == name]
    options["tools"] = [] if request.tool_choice == "none" else tools
    options["tool_required"] = required
    options["parallel_tool_calls"] = request.parallel_tool_calls is not False
    messages = request.messages
    try:
        for msg in messages:
            if not isinstance(msg, dict):
                raise ValueError("Each message must be a JSON object.")
            normalize_message(msg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    instructions = []
    route_meta: dict[str, Any] | None = None
    if (
        tool_routing_enabled
        and len(options["tools"]) >= 2
        and request.tool_choice != "none"
        and not isinstance(request.tool_choice, NamedToolChoice)
    ):
        if decision_service.is_loaded():
            route_decision = await route_tools_with_decision(
                decision_service,
                messages,
                options["tools"],
                required=required,
            )
            if route_decision.mode not in ("fallback", "passthrough_complex"):
                options["tools"] = route_decision.selected_tools
            if route_decision.mode != "fallback":
                route_meta = route_decision.to_metadata()
                if guidance := format_routing_guidance(route_decision):
                    instructions.append(guidance)
        else:
            if getattr(service, "engine", None) is not None:
                decision_service.start_background_warm()
    if required:
        instructions.append("You must respond by calling " + (f"the {name} function." if isinstance(request.tool_choice, NamedToolChoice) else "at least one of the available functions."))
    if stats_tracking_enabled and getattr(service, "engine", None) is not None:
        sample = extract_prompt_sample(
            request.messages,
            tool_top=(route_meta.get("top_tool") if route_meta else None),
        )
        if sample is not None:
            stats_tracker.enqueue(sample)
    if request.parallel_tool_calls is False and options["tools"]:
        instructions.append("Call no more than one function in this response.")
    # Merge client-supplied skills with any registered plugin/runtime skills from ExtensionRegistry.
    merged_skills: list[tuple[str, str]] = []
    seen_skill_names: set[str] = set()
    if request.skills:
        for skill in request.skills:
            merged_skills.append((skill.name, skill.instructions))
            seen_skill_names.add(skill.name)
    is_dialog_req = any(
        (m.get("role") == "system" and "SPOKEN DIALOG MODE" in str(m.get("content") or ""))
        for m in messages
    )
    for reg_skill in registry.list_skills(enabled_only=True, dialog_mode=is_dialog_req):
        if reg_skill.system_prompt:
            instructions.append(reg_skill.system_prompt)
        if reg_skill.name not in seen_skill_names:
            merged_skills.append((reg_skill.name, reg_skill.instructions))
            seen_skill_names.add(reg_skill.name)
    if merged_skills:
        skill_text = "\n\n".join(f"Skill: {sname}\n{sinst}" for sname, sinst in merged_skills)
        instructions.append("Use these client-provided skill instructions when relevant:\n\n" + skill_text)
    if instructions:
        # Place auxiliary guidance/skills AFTER any leading client system messages so the
        # primary system prompt (personality, math rules, automation rules) stays first.
        insert_at = 0
        while insert_at < len(messages) and messages[insert_at].get("role") == "system":
            insert_at += 1
        messages = [*messages[:insert_at], {"role": "system", "content": "\n\n".join(instructions)}, *messages[insert_at:]]
    stops = [request.stop] if isinstance(request.stop, str) else (request.stop or [])
    if len(stops) > 4 or any(not item for item in stops):
        raise HTTPException(status_code=400, detail="Provide up to four non-empty stop strings.")
    options["stop"] = stops
    options["seed"] = request.seed
    completion_id = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())

    def chunk(delta, finish_reason=None):
        return {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": response_model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

    if request.stream:
        sse_head = (
            f'data: {{"id":{json.dumps(completion_id)},"object":"chat.completion.chunk",'
            f'"created":{created},"model":{json.dumps(response_model_id)},"choices":[{{"index":0,"delta":'
        ).encode("utf-8")
        sse_tail = b',"finish_reason":null}]}\n\n'
        sse_role_chunk = sse_head + b'{"role":"assistant","content":""}' + sse_tail
        sse_content_prefix = sse_head + b'{"content":'
        sse_reasoning_prefix = sse_head + b'{"reasoning_content":'
        sse_delta_suffix = b"}" + sse_tail

        async def generate_events():
            yield sse_role_chunk
            try:
                async for event in service.stream(messages, options):
                    if event.kind == "token":
                        yield sse_content_prefix + json.dumps(event.data, ensure_ascii=False).encode("utf-8") + sse_delta_suffix
                    elif event.kind == "reasoning":
                        yield sse_reasoning_prefix + json.dumps(event.data, ensure_ascii=False).encode("utf-8") + sse_delta_suffix
                    elif event.kind == "error":
                        yield b"data: " + json.dumps({"error": {"message": event.data, "type": "inference_error"}}).encode("utf-8") + b"\n\n"
                    else:
                        calls = event.data.get("tool_calls", [])
                        if calls:
                            yield b"data: " + json.dumps(chunk({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}), ensure_ascii=False).encode("utf-8") + b"\n\n"
                        final_chunk = chunk({}, event.data.get("finish_reason", "stop"))
                        if event.data.get("metrics") or route_meta:
                            m = dict(event.data.get("metrics") or {})
                            if route_meta:
                                m["tool_route"] = route_meta
                            final_chunk["metrics"] = m
                        yield b"data: " + json.dumps(final_chunk).encode("utf-8") + b"\n\n"
                        if request.stream_options and request.stream_options.get("include_usage"):
                            usage = {"id": completion_id, "object": "chat.completion.chunk", "created": created,
                                     "model": response_model_id, "choices": [], "usage": event.data.get("usage", {})}
                            yield b"data: " + json.dumps(usage).encode("utf-8") + b"\n\n"
            except RuntimeError as exc:
                record("ERROR", "inference", "stream.failed", "Chat stream ended before completion.", error=exc)
                yield b"data: " + json.dumps({"error": {"message": str(exc), "type": "inference_error"}}).encode("utf-8") + b"\n\n"
            yield b"data: [DONE]\n\n"

        return StreamingResponse(
            generate_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    content = []
    reasoning_parts = []
    result = {}
    try:
        complete_fn = getattr(service, "complete", None)
        if complete_fn is not None:
            content, reasoning_parts, result = await complete_fn(messages, options)
        else:
            async for event in service.stream(messages, options):
                if event.kind == "token":
                    content.append(event.data)
                elif event.kind == "reasoning":
                    reasoning_parts.append(event.data)
                elif event.kind == "error":
                    raise HTTPException(status_code=500, detail=event.data)
                else:
                    result = event.data
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    calls = result.get("tool_calls", [])
    message = {"role": "assistant", "content": "".join(content) if content or not calls else None}
    reasoning_text = "".join(reasoning_parts) or result.get("reasoning_content")
    if reasoning_text:
        message["reasoning_content"] = reasoning_text
    if calls:
        message["tool_calls"] = calls
    payload = {"id": completion_id, "object": "chat.completion", "created": created, "model": response_model_id,
               "choices": [{"index": 0, "message": message,
                            "finish_reason": result.get("finish_reason", "stop")}],
               "usage": result.get("usage", {})}
    if result.get("metrics") or route_meta:
        m = dict(result.get("metrics") or {})
        if route_meta:
            m["tool_route"] = route_meta
        payload["metrics"] = m
    return payload


@app.get("/_gwc/runtime")
async def gwc_runtime():
    lan = [f"http://{ip}:8297" for ip in _lan_ipv4_addresses()]
    return {
        "mode": "web",
        "tray_active": False,
        "backend_url": "http://127.0.0.1:8297",
        "mcp_url": "http://127.0.0.1:8297/mcp",
        "lan_urls": lan,
        "backend_lan_urls": lan,
    }


gwc_dist_dir = Path(__file__).resolve().parent.parent / "gwc_assets" / "dist"
if gwc_dist_dir.exists():
    app.mount("/", StaticFiles(directory=gwc_dist_dir, html=True), name="gwc")
