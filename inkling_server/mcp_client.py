"""MCP (Model Context Protocol) client manager supporting stdio and Streamable HTTP servers."""

import asyncio
import json
import os
import re
import sys
from typing import Any
from urllib.parse import urlsplit

import httpx

from .diagnostics import record


PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "inkling-studio", "version": "1.0.0"}


def _sanitize_tool_part(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", text)
    return cleaned.strip("_") or "tool"


def _make_exposed_name(server_name: str, tool_name: str, used: set[str]) -> str:
    base = f"mcp_{_sanitize_tool_part(server_name)}__{_sanitize_tool_part(tool_name)}"
    candidate = base[:64]
    suffix = 2
    while candidate in used:
        tag = f"_{suffix}"
        candidate = base[: 64 - len(tag)] + tag
        suffix += 1
    used.add(candidate)
    return candidate


def _format_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Normalize an MCP tools/call result into a compact JSON-serializable object."""
    content = result.get("content")
    texts = []
    other = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                other.append(item)
                continue
            kind = item.get("type")
            if kind == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
            elif kind == "resource" and isinstance(item.get("resource"), dict):
                res = item["resource"]
                if isinstance(res.get("text"), str):
                    texts.append(res["text"])
                else:
                    other.append(res)
            else:
                other.append(item)
    payload: dict[str, Any] = {}
    if texts:
        payload["text"] = "\n".join(texts)
    if other:
        payload["content"] = other
    if "structuredContent" in result:
        payload["structuredContent"] = result["structuredContent"]
    if result.get("isError"):
        payload["isError"] = True
    if not payload:
        payload["result"] = result
    return payload


class StdioMcpConnection:
    """Async JSON-RPC 2.0 client over a local MCP server's stdin/stdout."""

    def __init__(self, config):
        self.config = config
        self.process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 1
        self._write_lock = asyncio.Lock()
        self._stderr_tail: list[str] = []

    async def start(self) -> list[dict[str, Any]]:
        if not self.config.command:
            raise ValueError("Stdio MCP server requires a command.")
        env = os.environ.copy()
        env.update(self.config.env or {})
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": env,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(os, "CREATE_NO_WINDOW", 0x08000000)
        self.process = await asyncio.create_subprocess_exec(
            self.config.command, *(self.config.args or []), **kwargs
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        try:
            await self.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            }, timeout=15.0)
            await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            return await self.list_tools()
        except Exception:
            await self.close()
            raise

    async def _read_stderr(self):
        assert self.process and self.process.stderr
        try:
            while True:
                line = await self.process.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self._stderr_tail.append(text[:400])
                    if len(self._stderr_tail) > 10:
                        self._stderr_tail.pop(0)
        except asyncio.CancelledError:
            pass

    async def _read_stdout(self):
        assert self.process and self.process.stdout
        try:
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    break
                raw = line.decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and "id" in msg and ("result" in msg or "error" in msg):
                    req_id = msg["id"]
                    fut = self._pending.pop(req_id, None)
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            fut.set_exception(RuntimeError(f"MCP error: {detail}"))
                        else:
                            fut.set_result(msg.get("result"))
        except asyncio.CancelledError:
            pass
        finally:
            stderr_note = (" | stderr: " + " ; ".join(self._stderr_tail[-3:])) if self._stderr_tail else ""
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError(f"MCP server '{self.config.name}' closed unexpectedly.{stderr_note}"))
            self._pending.clear()

    async def _send(self, payload: dict[str, Any]):
        if not self.process or not self.process.stdin or self.process.returncode is not None:
            raise RuntimeError(f"MCP server '{self.config.name}' is not running.")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self.process.stdin.write(data)
            await self.process.stdin.drain()

    async def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 60.0):
        req_id = self._next_id
        self._next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params
        try:
            await self._send(body)
            return await asyncio.wait_for(fut, timeout=timeout)
        except BaseException:
            self._pending.pop(req_id, None)
            raise

    async def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor = None
        for _ in range(20):
            params = {"cursor": cursor} if cursor else {}
            res = await self.request("tools/list", params, timeout=15.0) or {}
            tools.extend(res.get("tools", []))
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = await self.request("tools/call", {"name": name, "arguments": arguments}, timeout=60.0)
        return _format_tool_result(res if isinstance(res, dict) else {"result": res})

    async def close(self):
        for fut in self._pending.values():
            if not fut.done():
                fut.cancel()
        self._pending.clear()
        if self.process is not None:
            try:
                if self.process.stdin and not self.process.stdin.is_closing():
                    self.process.stdin.close()
            except Exception:
                pass
            if self.process.returncode is None:
                try:
                    self.process.terminate()
                    await asyncio.wait_for(self.process.wait(), timeout=2.0)
                except Exception:
                    try:
                        self.process.kill()
                        await asyncio.wait_for(self.process.wait(), timeout=2.0)
                    except Exception:
                        pass
            transport = getattr(self.process, "_transport", None)
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
            self.process = None
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        self._reader_task = self._stderr_task = None


class HttpMcpConnection:
    """Async JSON-RPC 2.0 client over MCP Streamable HTTP transport."""

    def __init__(self, config):
        self.config = config
        self.client: httpx.AsyncClient | None = None
        self.session_id: str | None = None
        self._next_id = 1

    async def start(self) -> list[dict[str, Any]]:
        url = self.config.url or ""
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("HTTP MCP server requires a valid http:// or https:// URL.")
        self.client = httpx.AsyncClient(timeout=60.0)
        try:
            await self.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            }, timeout=15.0)
            await self._notify("notifications/initialized")
            return await self.list_tools()
        except Exception:
            await self.close()
            raise

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            **(self.config.headers or {}),
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _parse_response(self, response: httpx.Response, req_id: int) -> Any:
        if "mcp-session-id" in response.headers:
            self.session_id = response.headers["mcp-session-id"]
        ctype = response.headers.get("content-type", "")
        messages = []
        if "text/event-stream" in ctype:
            for line in response.text.splitlines():
                if line.startswith("data: "):
                    payload = line[6:].strip()
                    if payload and payload != "[DONE]":
                        try:
                            messages.append(json.loads(payload))
                        except json.JSONDecodeError:
                            pass
        else:
            parsed = response.json()
            messages = parsed if isinstance(parsed, list) else [parsed]
        for msg in messages:
            if isinstance(msg, dict) and msg.get("id") == req_id:
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise RuntimeError(f"MCP error: {detail}")
                return msg.get("result")
        raise RuntimeError("MCP HTTP server returned no matching JSON-RPC response.")

    async def _notify(self, method: str, params: dict[str, Any] | None = None):
        if not self.client:
            return
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        try:
            await self.client.post(self.config.url, json=body, headers=self._headers(), timeout=10.0)
        except Exception:
            pass

    async def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 60.0):
        if not self.client:
            raise RuntimeError(f"MCP server '{self.config.name}' is not connected.")
        req_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params
        response = await self.client.post(self.config.url, json=body, headers=self._headers(), timeout=timeout)
        response.raise_for_status()
        return self._parse_response(response, req_id)

    async def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor = None
        for _ in range(20):
            params = {"cursor": cursor} if cursor else {}
            res = await self.request("tools/list", params, timeout=15.0) or {}
            tools.extend(res.get("tools", []))
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = await self.request("tools/call", {"name": name, "arguments": arguments}, timeout=60.0)
        return _format_tool_result(res if isinstance(res, dict) else {"result": res})

    async def close(self):
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        self.session_id = None


class McpManager:
    """Manage configured MCP server connections and expose their tools in OpenAI format."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._configs: list[Any] = []
        self._connections: dict[str, StdioMcpConnection | HttpMcpConnection] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._tools: list[dict[str, Any]] = []
        self._tool_map: dict[str, tuple[str, str]] = {}
        self._status_cache: dict[str, Any] = {"servers": [], "tool_count": 0}

    def _rebuild_status_cache(self):
        servers = []
        for cfg in self._configs:
            info = self._states.get(cfg.name, {"name": cfg.name, "transport": cfg.transport, "enabled": cfg.enabled,
                                               "state": "disconnected", "error": None, "raw_tools": []})
            servers.append({
                "name": info["name"],
                "transport": info["transport"],
                "enabled": info["enabled"],
                "state": info["state"],
                "error": info["error"],
                "tool_count": len(info["raw_tools"]),
                "tools": [t.get("name") for t in info["raw_tools"] if isinstance(t, dict) and t.get("name")],
            })
        self._status_cache = {"servers": servers, "tool_count": len(self._tools)}

    def _rebuild_tool_index(self):
        used: set[str] = set()
        openai_tools: list[dict[str, Any]] = []
        tool_map: dict[str, tuple[str, str]] = {}
        for cfg in self._configs:
            info = self._states.get(cfg.name)
            if not info or info["state"] != "connected":
                continue
            for tool in info["raw_tools"]:
                orig_name = tool.get("name")
                if not isinstance(orig_name, str) or not orig_name:
                    continue
                exposed = _make_exposed_name(cfg.name, orig_name, used)
                schema = tool.get("inputSchema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}
                desc = tool.get("description") or f"MCP tool {orig_name} from {cfg.name}"
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": exposed,
                        "description": f"[{cfg.name}] {desc}",
                        "parameters": schema,
                    },
                })
                tool_map[exposed] = (cfg.name, orig_name)
        self._tools = openai_tools
        self._tool_map = tool_map
        self._rebuild_status_cache()

    async def _connect_one(self, cfg):
        if not cfg.enabled:
            return cfg.name, None, {
                "name": cfg.name, "transport": cfg.transport, "enabled": False,
                "state": "disabled", "error": None, "raw_tools": [],
            }
        conn = StdioMcpConnection(cfg) if cfg.transport == "stdio" else HttpMcpConnection(cfg)
        try:
            raw_tools = await conn.start()
            return cfg.name, conn, {
                "name": cfg.name, "transport": cfg.transport, "enabled": True,
                "state": "connected", "error": None, "raw_tools": raw_tools,
            }
        except Exception as exc:
            record("ERROR", "mcp", "connection.failed", "Could not initialize a configured MCP connection.",
                   error=exc, hint="Check the configured transport, endpoint or stdio command.")
            await conn.close()
            return cfg.name, None, {
                "name": cfg.name, "transport": cfg.transport, "enabled": True,
                "state": "error", "error": str(exc), "raw_tools": [],
            }

    async def sync(self, configs: list[Any]) -> dict[str, Any]:
        """Connect enabled MCP servers concurrently and close removed/disabled ones."""
        async with self._lock:
            await self._close_all_unlocked()
            self._configs = list(configs)
            if self._configs:
                results = await asyncio.gather(*(self._connect_one(cfg) for cfg in self._configs))
                for name, conn, state in results:
                    if conn is not None:
                        self._connections[name] = conn
                    self._states[name] = state
            self._rebuild_tool_index()
            return self.status()

    async def refresh(self) -> dict[str, Any]:
        return await self.sync(self._configs)

    def status(self) -> dict[str, Any]:
        return self._status_cache

    def openai_tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    async def call_tool(self, exposed_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ValueError("MCP tool arguments must be an object.")
        target = self._tool_map.get(exposed_name)
        if target is None:
            raise ValueError(f"Unknown or disconnected MCP tool: {exposed_name}")
        server_name, orig_name = target
        conn = self._connections.get(server_name)
        if conn is None:
            raise ValueError(f"MCP server '{server_name}' is not connected.")
        result = await conn.call_tool(orig_name, arguments)
        if isinstance(result, dict) and result.get("isError"):
            record("ERROR", "mcp", "upstream_tool.failed", "The remote MCP server reported a tool failure.",
                   hint="Check the remote server diagnostics and the tool argument schema.")
        return result

    async def _close_all_unlocked(self):
        conns = list(self._connections.values())
        self._connections.clear()
        self._states.clear()
        self._tools = []
        self._tool_map = {}
        self._status_cache = {"servers": [], "tool_count": 0}
        if conns:
            await asyncio.gather(*(conn.close() for conn in conns), return_exceptions=True)

    async def shutdown(self):
        async with self._lock:
            await self._close_all_unlocked()
            self._configs = []
