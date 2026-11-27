"""Streamable HTTP MCP server endpoint exposing Inkling 2 Mini as MCP tools."""

import json
from typing import Any

from .diagnostics import record
from .decision import DecisionRequest
from .settings import Settings

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "inkling-studio", "version": "1.0.0"}

MCP_SERVER_TOOLS = [
    {
        "name": "inkling_decide",
        "description": "Score structured choice, yes/no, or ordinal decisions using the local KnowLine System 1 model.",
        "inputSchema": DecisionRequest.model_json_schema(),
    },
    {
        "name": "inkling_status",
        "description": "Get Inkling Studio's model state, GPU memory, Windows memory, and last generation metrics.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "inkling_chat",
        "description": "Generate a local completion with Inkling 2 Mini (the model must be loaded).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User prompt to send to Inkling 2 Mini."},
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 10,
                    "description": "Optional list of image URLs (HTTP/S or base64 data URLs) to pass alongside the prompt for single- or multi-image vision input.",
                },
                "system": {"type": "string", "description": "Optional system instruction."},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
                    "description": "Optional reasoning effort override.",
                },
                "max_tokens": {"type": "integer", "minimum": 1, "maximum": 1048576},
                "temperature": {"type": "number", "minimum": 0, "maximum": 2},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "voice_list",
        "description": "List available local TTS engines (magpie, kokoro, qwen3), their supported voices, and the currently active voice and speed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {
                    "type": "string",
                    "enum": ["magpie", "kokoro", "qwen3"],
                    "description": "Optional TTS engine filter.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "voice_set",
        "description": "Change Inkling Studio's active TTS engine, voice/speaker, and/or speed (persisted immediately across thinking cues and spoken responses).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {
                    "type": "string",
                    "enum": ["magpie", "kokoro", "qwen3"],
                    "description": "Optional TTS engine to activate.",
                },
                "voice": {
                    "type": "string",
                    "description": "Voice/speaker name (e.g. Aria, Jason, John, Leo, Sofia for magpie; af_heart, af_bella, am_michael for kokoro; Ryan, Serena for qwen3).",
                },
                "speed": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 2.0,
                    "description": "Optional speech/playback speed multiplier (0.5 to 2.0).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "web_search",
        "description": "Search the live web (DuckDuckGo by default, or Tavily/Brave/SearXNG) for current facts, documentation, or news.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                "topic": {"type": "string", "enum": ["general", "news"]},
                "timelimit": {"type": "string", "enum": ["d", "w", "m", "y"]},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch a public HTTP(S) webpage and extract clean readable text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL."},
                "max_chars": {"type": "integer", "minimum": 500, "maximum": 20000},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    },
]


def _ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


async def handle_mcp_request(payload, service, voice_manager=None, search_manager=None, decision_service=None):
    reply = await _dispatch(payload, service, voice_manager, search_manager, decision_service)
    if isinstance(payload, dict) and payload.get("method") == "tools/call" and reply:
        params = payload.get("params")
        name = params.get("name") if isinstance(params, dict) else None
        known = next((tool["name"] for tool in MCP_SERVER_TOOLS if tool["name"] == name), "unknown")
        failed = "error" in reply or reply.get("result", {}).get("isError", False)
        record("ERROR" if failed else "INFO", "mcp", "tool.failed" if failed else "tool.completed",
               f"MCP tool {known} " + ("failed. Check availability, arguments and backend state." if failed else "completed."))
    return reply


async def _dispatch(payload: Any, service, voice_manager=None, search_manager=None, decision_service=None) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP request; returns None for notifications."""
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return _err(None, -32600, "Invalid JSON-RPC 2.0 request.")
    method = payload.get("method")
    req_id = payload.get("id")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

    if not isinstance(method, str):
        return _err(req_id, -32600, "Missing JSON-RPC method.")

    # Notifications have no id and expect no JSON-RPC response body.
    if req_id is None and method.startswith("notifications/"):
        return None

    if method == "initialize":
        client_version = params.get("protocolVersion")
        supported = ("2024-11-05", "2025-03-26", "2025-06-18")
        version = client_version if isinstance(client_version, str) and client_version in supported else PROTOCOL_VERSION
        return _ok(req_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        })
    if method == "ping":
        return _ok(req_id, {})
    if method == "tools/list":
        return _ok(req_id, {"tools": MCP_SERVER_TOOLS})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return _err(req_id, -32602, "Tool arguments must be an object.")
        if name == "inkling_decide":
            if decision_service is None:
                return _ok(req_id, {"content": [{"type": "text", "text": "Decision service is unavailable."}], "isError": True})
            try:
                result = await decision_service.decide(arguments)
                return _ok(req_id, {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}], "isError": False})
            except Exception as exc:
                return _ok(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
        if name == "inkling_status":
            st = service.status()
            return _ok(req_id, {
                "content": [{"type": "text", "text": json.dumps(st, ensure_ascii=False)}],
                "isError": False,
            })
        if name == "inkling_chat":
            prompt = arguments.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return _ok(req_id, {"content": [{"type": "text", "text": "prompt must be a non-empty string."}], "isError": True})
            if service.state != "loaded":
                return _ok(req_id, {"content": [{"type": "text", "text": "Load the Inkling model before calling inkling_chat."}], "isError": True})
            messages = []
            if isinstance(arguments.get("system"), str) and arguments["system"].strip():
                messages.append({"role": "system", "content": arguments["system"]})
            raw_images = arguments.get("images")
            if isinstance(raw_images, list) and raw_images:
                parts = [{"type": "image_url", "image_url": {"url": str(u)}} for u in raw_images[:10] if isinstance(u, str) and u.strip()]
                parts.append({"type": "text", "text": prompt})
                messages.append({"role": "user", "content": parts})
            else:
                messages.append({"role": "user", "content": prompt})
            options = service.settings.generation.model_dump()
            options["response_format"] = {"type": "text"}
            options.pop("json_schema", None)
            options.pop("system_prompt", None)
            options["tools"] = []
            options["tool_required"] = False
            options["parallel_tool_calls"] = True
            options["stop"] = []
            options["seed"] = None
            for key in ("reasoning_effort", "max_tokens", "temperature"):
                if key in arguments and arguments[key] is not None:
                    options[key] = arguments[key]
            pieces: list[str] = []
            try:
                async for event in service.stream(messages, options):
                    if event.kind == "token":
                        pieces.append(event.data)
                    elif event.kind == "error":
                        return _ok(req_id, {"content": [{"type": "text", "text": str(event.data)}], "isError": True})
            except Exception as exc:
                return _ok(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
            return _ok(req_id, {
                "content": [{"type": "text", "text": "".join(pieces)}],
                "isError": False,
            })
        if name == "voice_list":
            if voice_manager is None:
                return _ok(req_id, {"content": [{"type": "text", "text": "Voice manager is unavailable."}], "isError": True})
            try:
                data = voice_manager.list_voices(engine=arguments.get("engine"))
                return _ok(req_id, {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}], "isError": False})
            except Exception as exc:
                return _ok(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
        if name == "voice_set":
            if voice_manager is None:
                return _ok(req_id, {"content": [{"type": "text", "text": "Voice manager is unavailable."}], "isError": True})
            try:
                resolved = voice_manager.resolve_voice_change(
                    engine=arguments.get("engine"),
                    voice=arguments.get("voice"),
                    speed=arguments.get("speed"),
                )
                next_settings = Settings(
                    load=service.settings.load,
                    generation=service.settings.generation,
                    mcp_servers=service.settings.mcp_servers,
                    voice=resolved["voice_settings"],
                    search=service.settings.search,
                )
                await service.update_settings(next_settings)
                out = {
                    "ok": True,
                    "active_engine": resolved["active_engine"],
                    "active_voice": resolved["active_voice"],
                    "active_speed": resolved["active_speed"],
                }
                return _ok(req_id, {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False})
            except Exception as exc:
                return _ok(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
        if name in ("web_search", "web_fetch"):
            if search_manager is None:
                return _ok(req_id, {"content": [{"type": "text", "text": "Web search manager is unavailable."}], "isError": True})
            try:
                out = await search_manager.call_tool(name, arguments)
                return _ok(req_id, {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False})
            except Exception as exc:
                return _ok(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
        return _err(req_id, -32602, f"Unknown tool: {name}")
    return _err(req_id, -32601, f"Method not found: {method}")
