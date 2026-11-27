import asyncio
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.mcp_client import McpManager
from inkling_server.service import StreamEvent
from inkling_server.settings import McpServerConfig, Settings


STDIO_MOCK_SERVER = r'''
import json
import os
import sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if req_id is None:
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-stdio", "version": "1.0"},
            },
        }
    elif method == "tools/list":
        cursor = params.get("cursor")
        if not cursor:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "echo",
                            "description": "Echo text with env tag",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                                "required": ["text"],
                            },
                        }
                    ],
                    "nextCursor": "page2",
                },
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "fail.tool",
                            "description": "Returns tool error",
                            "inputSchema": {"type": "object", "properties": {}},
                        }
                    ]
                },
            }
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo":
            tag = os.environ.get("MOCK_TAG", "none")
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{tag}:{args.get('text', '')}"}],
                    "structuredContent": {"echoed": args.get("text", "")},
                    "isError": False,
                },
            }
        elif name == "fail.tool":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": "boom"}], "isError": True},
            }
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown tool {name}"}}
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''


class FakeMcpService:
    def __init__(self):
        self.settings = Settings()
        self.state = "loaded"
        self.last_messages = None
        self.last_options = None

    def status(self):
        return {"state": self.state, "error": None, "settings": self.settings.model_dump(), "gpu_memory": None}

    async def update_settings(self, settings):
        self.settings = settings
        return self.status()

    async def unload(self):
        self.state = "unloaded"
        return self.status()

    async def stream(self, messages, options):
        self.last_messages = messages
        self.last_options = options
        yield StreamEvent("token", f"Echo: {messages[-1]['content']}")
        yield StreamEvent("done", {"finish_reason": "stop", "tool_calls": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})


class McpClientTest(unittest.TestCase):
    def test_stdio_client_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_mcp.py"
            script.write_text(STDIO_MOCK_SERVER, encoding="utf-8")

            async def run():
                mgr = McpManager()
                try:
                    configs = [
                        McpServerConfig(
                            name="demo",
                            transport="stdio",
                            enabled=True,
                            command=sys.executable,
                            args=[str(script)],
                            env={"MOCK_TAG": "ok"},
                        ),
                        McpServerConfig(
                            name="off",
                            transport="stdio",
                            enabled=False,
                            command=sys.executable,
                            args=[str(script)],
                        ),
                        McpServerConfig(
                            name="broken",
                            transport="stdio",
                            enabled=True,
                            command="nonexistent_mcp_binary_xyz_12345",
                        ),
                    ]
                    st = await mgr.sync(configs)
                    by_name = {s["name"]: s for s in st["servers"]}
                    self.assertEqual(by_name["demo"]["state"], "connected")
                    self.assertEqual(by_name["demo"]["tools"], ["echo", "fail.tool"])
                    self.assertEqual(by_name["off"]["state"], "disabled")
                    self.assertEqual(by_name["broken"]["state"], "error")
                    self.assertTrue(by_name["broken"]["error"])
                    self.assertEqual(st["tool_count"], 2)

                    tools = mgr.openai_tools()
                    names = [t["function"]["name"] for t in tools]
                    self.assertEqual(names, ["mcp_demo__echo", "mcp_demo__fail_tool"])

                    res = await mgr.call_tool("mcp_demo__echo", {"text": "hello"})
                    self.assertEqual(res["text"], "ok:hello")
                    self.assertEqual(res["structuredContent"], {"echoed": "hello"})

                    err_res = await mgr.call_tool("mcp_demo__fail_tool", {})
                    self.assertTrue(err_res["isError"])
                    self.assertEqual(err_res["text"], "boom")

                    with self.assertRaises(ValueError):
                        await mgr.call_tool("mcp_demo__unknown", {})

                    refreshed = await mgr.refresh()
                    self.assertEqual(refreshed["tool_count"], 2)
                finally:
                    await mgr.shutdown()
                    self.assertEqual(mgr.openai_tools(), [])
                    self.assertEqual(mgr.status()["servers"], [])

            asyncio.run(run())

    def test_http_streamable_client_json_and_sse(self):
        seen_sessions = []
        seen_auth = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_auth.append(self.headers.get("Authorization"))
                seen_sessions.append(self.headers.get("Mcp-Session-Id"))
                method = body.get("method")
                req_id = body.get("id")
                if req_id is None:
                    self.send_response(202)
                    self.end_headers()
                    return
                if method == "initialize":
                    payload = json.dumps({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "http-mock", "version": "1.0"}},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "sess-42")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif method == "tools/list":
                    # Test text/event-stream SSE response format
                    sse = ("event: message\ndata: " + json.dumps({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"tools": [{"name": "add", "description": "Add ints", "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}]},
                    }) + "\n\n").encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                elif method == "tools/call":
                    args = body["params"]["arguments"]
                    total = args["a"] + args["b"]
                    payload = json.dumps({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": str(total)}]},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            async def run():
                mgr = McpManager()
                try:
                    cfg = McpServerConfig(
                        name="calc",
                        transport="http",
                        enabled=True,
                        url=f"http://127.0.0.1:{port}/mcp",
                        headers={"Authorization": "Bearer secret-token"},
                    )
                    st = await mgr.sync([cfg])
                    self.assertEqual(st["tool_count"], 1)
                    self.assertEqual(mgr.openai_tools()[0]["function"]["name"], "mcp_calc__add")
                    res = await mgr.call_tool("mcp_calc__add", {"a": 19, "b": 23})
                    self.assertEqual(res["text"], "42")
                finally:
                    await mgr.shutdown()

            asyncio.run(run())
            self.assertTrue(all(a == "Bearer secret-token" for a in seen_auth))
            # Session ID returned on initialize must be sent on subsequent requests
            self.assertEqual(seen_sessions[0], None)
            self.assertTrue(all(s == "sess-42" for s in seen_sessions[1:]))
        finally:
            server.shutdown()
            server.server_close()


class McpServerAndApiTest(unittest.TestCase):
    def setUp(self):
        class FakeBrowser:
            async def shutdown(self):
                pass

        self.service = FakeMcpService()
        self.mgr = McpManager()
        self.p1 = patch("inkling_server.app.service", self.service)
        self.p2 = patch("inkling_server.app.mcp_manager", self.mgr)
        self.p3 = patch("inkling_server.app.browser", FakeBrowser())
        self.p1.start()
        self.p2.start()
        self.p3.start()
        self.addCleanup(self.p1.stop)
        self.addCleanup(self.p2.stop)
        self.addCleanup(self.p3.stop)
        self._client_cm = TestClient(app)
        self.client = self._client_cm.__enter__()
        self.addCleanup(self._client_cm.__exit__, None, None, None)

    def tearDown(self):
        pass

    def test_mcp_server_endpoint_lifecycle_and_tools(self):
        # Foreign origin rejected
        res_evil = self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Origin": "https://evil.example"})
        self.assertEqual(res_evil.status_code, 403)

        # Initialize with newer protocol version negotiation
        res_init = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
        })
        self.assertEqual(res_init.status_code, 200)
        init_data = res_init.json()
        self.assertEqual(init_data["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(init_data["result"]["serverInfo"]["name"], "inkling-studio")

        # Notification returns 202 with empty body
        res_notif = self.client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual(res_notif.status_code, 202)

        # Ping
        res_ping = self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(res_ping.json(), {"jsonrpc": "2.0", "id": 2, "result": {}})

        # tools/list
        res_list = self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = [t["name"] for t in res_list.json()["result"]["tools"]]
        self.assertEqual(tool_names, ["inkling_decide", "inkling_status", "inkling_chat", "voice_list", "voice_set", "web_search", "web_fetch"])

        # tools/call voice_list
        res_vlist = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 31, "method": "tools/call",
            "params": {"name": "voice_list", "arguments": {}},
        })
        vlist_payload = json.loads(res_vlist.json()["result"]["content"][0]["text"])
        self.assertFalse(res_vlist.json()["result"]["isError"])
        self.assertEqual(set(vlist_payload["engines"].keys()), {"magpie", "kokoro", "qwen3"})
        self.assertIn("Leo", vlist_payload["engines"]["magpie"]["voices"])

        # tools/call voice_set
        res_vset = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 32, "method": "tools/call",
            "params": {"name": "voice_set", "arguments": {"voice": "Leo", "engine": "magpie", "speed": 1.35}},
        })
        vset_payload = json.loads(res_vset.json()["result"]["content"][0]["text"])
        self.assertFalse(res_vset.json()["result"]["isError"])
        self.assertEqual(vset_payload["active_engine"], "magpie")
        self.assertEqual(vset_payload["active_voice"], "Leo")
        self.assertEqual(self.service.settings.voice.magpie_voice, "Leo")
        self.assertAlmostEqual(self.service.settings.voice.magpie_speed, 1.35)

        # tools/call inkling_status
        res_status = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "inkling_status", "arguments": {}},
        })
        status_payload = json.loads(res_status.json()["result"]["content"][0]["text"])
        self.assertEqual(status_payload["state"], "loaded")
        self.assertFalse(res_status.json()["result"]["isError"])

        # tools/call inkling_chat (loaded)
        res_chat = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {
                "name": "inkling_chat",
                "arguments": {"prompt": "Hello MCP", "system": "Be brief", "reasoning_effort": "low", "max_tokens": 64},
            },
        })
        chat_result = res_chat.json()["result"]
        self.assertFalse(chat_result["isError"])
        self.assertEqual(chat_result["content"][0]["text"], "Echo: Hello MCP")
        self.assertEqual(self.service.last_messages[0]["role"], "system")
        self.assertEqual(self.service.last_options["reasoning_effort"], "low")
        self.assertEqual(self.service.last_options["max_tokens"], 64)

        # tools/call inkling_chat with multi-image inputs + text
        res_multi_img = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 51, "method": "tools/call",
            "params": {
                "name": "inkling_chat",
                "arguments": {
                    "prompt": "Compare these two images",
                    "images": ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
                },
            },
        })
        self.assertFalse(res_multi_img.json()["result"]["isError"])
        self.assertIsInstance(self.service.last_messages[-1]["content"], list)
        self.assertEqual([p["type"] for p in self.service.last_messages[-1]["content"]], ["image_url", "image_url", "text"])

        # tools/call inkling_chat (unloaded returns isError: True)
        self.service.state = "unloaded"
        res_unloaded = self.client.post("/mcp", json={
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "inkling_chat", "arguments": {"prompt": "Hi"}},
        })
        self.assertTrue(res_unloaded.json()["result"]["isError"])

        # Batch JSON-RPC, empty batch, unknown method, invalid JSON
        res_batch = self.client.post("/mcp", json=[
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 7, "method": "ping"},
            {"jsonrpc": "2.0", "id": 8, "method": "nope"},
        ])
        self.assertEqual(res_batch.status_code, 200)
        batch = res_batch.json()
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0]["result"], {})
        self.assertEqual(batch[1]["error"]["code"], -32601)

        self.assertEqual(self.client.post("/mcp", json=[]).status_code, 400)
        self.assertEqual(self.client.post("/mcp", content="{bad", headers={"Content-Type": "application/json"}).status_code, 400)

    def test_mcp_management_routes_and_settings_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_mcp.py"
            script.write_text(STDIO_MOCK_SERVER, encoding="utf-8")

            body = self.service.settings.model_dump()
            body["mcp_servers"] = [{
                "name": "local",
                "transport": "stdio",
                "enabled": True,
                "command": sys.executable,
                "args": [str(script)],
                "env": {"MOCK_TAG": "api"},
            }]
            local = {"Origin": "http://127.0.0.1:8297"}
            evil = {"Origin": "https://evil.example"}

            res = self.client.put("/api/settings", json=body, headers=local)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["mcp"]["tool_count"], 2)

            status_res = self.client.get("/api/mcp/status")
            self.assertEqual(status_res.status_code, 200)
            self.assertEqual(status_res.json()["servers"][0]["state"], "connected")

            tools_res = self.client.get("/api/mcp/tools")
            self.assertEqual(tools_res.status_code, 200)
            self.assertEqual(tools_res.json()["tools"][0]["function"]["name"], "mcp_local__echo")

            # Foreign origin blocked on mutating MCP endpoints
            self.assertEqual(self.client.post("/api/mcp/refresh", headers=evil).status_code, 403)
            self.assertEqual(self.client.post("/api/mcp/call", json={"name": "mcp_local__echo", "arguments": {"text": "x"}}, headers=evil).status_code, 403)

            call_res = self.client.post("/api/mcp/call", json={"name": "mcp_local__echo", "arguments": {"text": "world"}}, headers=local)
            self.assertEqual(call_res.status_code, 200)
            self.assertEqual(call_res.json()["text"], "api:world")

            refresh_res = self.client.post("/api/mcp/refresh", headers=local)
            self.assertEqual(refresh_res.status_code, 200)
            self.assertEqual(refresh_res.json()["tool_count"], 2)

            # Duplicate server names rejected by Settings validation
            dup_body = dict(body, mcp_servers=[body["mcp_servers"][0], body["mcp_servers"][0]])
            self.assertEqual(self.client.put("/api/settings", json=dup_body, headers=local).status_code, 422)

            # Removing servers closes connections cleanly
            empty_body = dict(body, mcp_servers=[])
            clear_res = self.client.put("/api/settings", json=empty_body, headers=local)
            self.assertEqual(clear_res.status_code, 200)
            self.assertEqual(clear_res.json()["mcp"]["tool_count"], 0)


if __name__ == "__main__":
    unittest.main()
