import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.service import StreamEvent
from inkling_server.settings import Settings


class FakeService:
    def __init__(self):
        self.settings = Settings()
        self.state = "loaded"
        self.options = None
        self.race = False
        self.reply_calls = []
        self.reply_reasoning = None
        self.messages = None

    def status(self):
        return {"state": self.state, "settings": self.settings.model_dump()}

    async def update_settings(self, settings):
        self.settings = settings
        return {"state": self.state, "settings": settings.model_dump()}

    async def load(self):
        self.state = "loaded"
        return {"state": self.state}

    async def unload(self):
        self.state = "unloaded"
        return {"state": self.state}

    async def stream(self, messages, options):
        self.options = options
        self.messages = messages
        if self.race:
            raise RuntimeError("Load the model before generating a response.")
        if self.reply_reasoning:
            yield StreamEvent("reasoning", self.reply_reasoning)
        if not self.reply_calls:
            yield StreamEvent("token", "Hello")
        yield StreamEvent("done", {"finish_reason": "tool_calls" if self.reply_calls else "stop", "tool_calls": self.reply_calls,
                                   "reasoning_content": self.reply_reasoning,
                                   "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})


class ChatAPITest(unittest.TestCase):
    def setUp(self):
        self.service = FakeService()
        self.patcher = patch("inkling_server.app.service", self.service)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.payload = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Hi"}]}

    def test_completion_and_options(self):
        response = self.client.post("/v1/chat/completions", json=self.payload | {
            "max_tokens": 7, "max_completion_tokens": 3, "temperature": 0, "stop": ["END"],
            "context_compaction": False, "compaction_threshold": .7, "compaction_keep_turns": 5})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["choices"][0]["message"]["content"], "Hello")
        self.assertEqual(data["usage"]["total_tokens"], 3)
        self.assertEqual(self.service.options["max_tokens"], 3)
        self.assertEqual(self.service.options["stop"], ["END"])
        self.assertFalse(self.service.options["context_compaction"])
        self.assertEqual(self.service.options["compaction_threshold"], .7)
        self.assertEqual(self.service.options["compaction_keep_turns"], 5)

    def test_stream_and_usage(self):
        response = self.client.post("/v1/chat/completions", json=self.payload | {
            "stream": True, "stream_options": {"include_usage": True}})
        self.assertEqual(response.status_code, 200)
        lines = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        chunks = [json.loads(line) for line in lines[:-1]]
        self.assertEqual(chunks[1]["choices"][0]["delta"]["content"], "Hello")
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 3)

    def test_openai_error_shape_and_validation(self):
        for payload, code in ((self.payload | {"model": "unknown"}, 404),
                              (self.payload | {"messages": []}, 400),
                              (self.payload | {"stop": [""]}, 400),
                              (self.payload | {"n": 2}, 400)):
            with self.subTest(payload=payload):
                response = self.client.post("/v1/chat/completions", json=payload)
                self.assertEqual(response.status_code, code)
                self.assertEqual(response.json()["error"]["type"], "invalid_request_error")

    def test_unloaded_and_unload_race(self):
        self.service.state = "unloaded"
        response = self.client.post("/v1/chat/completions", json=self.payload)
        self.assertEqual(response.status_code, 409)
        self.service.state = "loaded"
        self.service.race = True
        response = self.client.post("/v1/chat/completions", json=self.payload)
        self.assertEqual(response.status_code, 409)
        response = self.client.post("/v1/chat/completions", json=self.payload | {"stream": True})
        self.assertIn('"type": "inference_error"', response.text)
        self.assertIn("data: [DONE]", response.text)

    def test_tool_calls_and_client_supplied_skills(self):
        tool = {"type": "function", "function": {"name": "weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
        call = {"id": "call_123", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}
        self.service.reply_calls = [call]
        body = self.payload | {"tools": [tool], "skills": [{"name": "concise", "instructions": "Be concise."}]}
        response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200)
        message = response.json()["choices"][0]["message"]
        self.assertIsNone(message["content"])
        self.assertEqual(message["tool_calls"], [call])
        self.assertEqual(response.json()["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(self.service.options["tools"][0]["function"]["name"], "weather")
        self.assertIn("Be concise.", self.service.messages[0]["content"])
        response = self.client.post("/v1/chat/completions", json=body | {"stream": True})
        lines = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
        self.assertEqual(lines[1]["choices"][0]["delta"]["tool_calls"][0], {"index": 0, **call})
        self.assertEqual(lines[2]["choices"][0]["finish_reason"], "tool_calls")
        self.client.post("/v1/chat/completions", json=body | {"tool_choice": "none"})
        self.assertEqual(self.service.options["tools"], [])
        self.assertEqual(self.client.post("/v1/chat/completions", json=body | {"tools": [tool, tool]}).status_code, 400)
        named = {"type": "function", "function": {"name": "weather"}}
        self.assertEqual(self.client.post("/v1/chat/completions", json=body | {"tool_choice": named, "parallel_tool_calls": False}).status_code, 200)
        self.assertTrue(self.service.options["tool_required"])
        self.assertFalse(self.service.options["parallel_tool_calls"])
        self.assertIn("must respond", self.service.messages[0]["content"])
        self.assertEqual(self.client.post("/v1/chat/completions", json=body | {"tool_choice": {"type": "function", "function": {"name": "missing"}}}).status_code, 400)

    def test_structured_response_formats(self):
        response = self.client.post('/v1/chat/completions', json=self.payload | {"response_format": {"type": "json_object"}})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.service.options['response_format'], {"type": "json_object", "schema": {"type": "object"}})
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        spec = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        response = self.client.post('/v1/chat/completions', json=self.payload | {"response_format": spec})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.service.options['response_format']['schema'], schema)
        invalid = {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "array"}}}
        self.assertEqual(self.client.post('/v1/chat/completions', json=self.payload | {"response_format": invalid}).status_code, 400)

    def test_mutating_api_routes_reject_foreign_origin(self):
        evil = {"Origin": "https://evil.example"}
        local = {"Origin": "http://127.0.0.1:8297"}
        settings_body = self.service.settings.model_dump()
        self.assertEqual(self.client.put("/api/settings", json=settings_body, headers=evil).status_code, 403)
        self.assertEqual(self.client.post("/api/model/load", headers=evil).status_code, 403)
        self.assertEqual(self.client.post("/api/model/unload", headers=evil).status_code, 403)
        self.assertEqual(self.client.put("/api/settings", json=settings_body, headers=local).status_code, 200)
        self.assertEqual(self.client.post("/api/model/load", headers=local).status_code, 200)
        self.assertEqual(self.client.post("/api/model/unload", headers=local).status_code, 200)

    def test_openai_client_compatibility_models_extra_fields_and_cors(self):
        # GET /v1/models and GET /v1/models/{model_id}
        res_list = self.client.get("/v1/models")
        self.assertEqual(res_list.status_code, 200)
        self.assertEqual(res_list.headers.get("access-control-allow-origin"), "*")
        self.assertEqual(res_list.json()["data"][0]["id"], "inkling-2-mini")

        res_one = self.client.get("/v1/models/inkling-2-mini")
        self.assertEqual(res_one.status_code, 200)
        self.assertEqual(res_one.headers.get("access-control-allow-origin"), "*")
        self.assertEqual(res_one.json()["id"], "inkling-2-mini")

        res_missing = self.client.get("/v1/models/does-not-exist")
        self.assertEqual(res_missing.status_code, 404)
        self.assertEqual(res_missing.headers.get("access-control-allow-origin"), "*")
        self.assertEqual(res_missing.json()["error"]["type"], "invalid_request_error")

        # Preflight CORS on /v1/* works, while /api/* does NOT expose wildcard CORS
        preflight = self.client.options("/v1/chat/completions", headers={"Origin": "https://app.cursor.so"})
        self.assertEqual(preflight.status_code, 204)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), "*")
        self.assertIn("POST", preflight.headers.get("access-control-allow-methods", ""))

        api_res = self.client.get("/api/browser/tools", headers={"Origin": "https://evil.example"})
        self.assertEqual(api_res.status_code, 200)
        self.assertIsNone(api_res.headers.get("access-control-allow-origin"))

        # Standard OpenAI fields sent by SDKs/IDEs are ignored instead of 400-rejected
        tool = {
            "type": "function",
            "extra_tool_field": True,
            "function": {
                "name": "lookup",
                "description": "Lookup info",
                "strict": True,
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
        compat_payload = self.payload | {
            "presence_penalty": 0.2,
            "frequency_penalty": 0.1,
            "user": "client-123",
            "store": False,
            "metadata": {"source": "openai-sdk"},
            "logit_bias": {"42": 1},
            "stream_options": {"include_usage": False, "custom_flag": True},
            "tools": [tool],
        }
        res_chat = self.client.post("/v1/chat/completions", json=compat_payload, headers={"Origin": "https://openwebui.local"})
        self.assertEqual(res_chat.status_code, 200)
        self.assertEqual(res_chat.headers.get("access-control-allow-origin"), "*")
        self.assertEqual(res_chat.json()["choices"][0]["message"]["content"], "Hello")

    def test_opencode_compatibility_reasoning_stream_and_tools(self):
        self.service.reply_reasoning = "Let me check the workspace."
        dotted_tool = {"type": "function", "function": {"name": "mcp.fs:read_file", "description": "Read", "parameters": None}}

        # reasoningEffort camelCase + streaming reasoning_content + usage
        res = self.client.post("/v1/chat/completions", json=self.payload | {
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoningEffort": "medium",
            "tools": [dotted_tool],
        })
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.service.options["reasoning_effort"], "medium")
        self.assertEqual(self.service.options["tools"][0]["function"]["parameters"], {"type": "object", "properties": {}})
        chunks = [json.loads(line[6:]) for line in res.text.splitlines() if line.startswith("data: {")]
        self.assertEqual(chunks[1]["choices"][0]["delta"]["reasoning_content"], "Let me check the workspace.")
        self.assertEqual(chunks[2]["choices"][0]["delta"]["content"], "Hello")
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 3)

        # reasoning: {"effort": "low"} + non-streaming reasoning_content
        res_sync = self.client.post("/v1/chat/completions", json=self.payload | {"reasoning": {"effort": "low"}})
        self.assertEqual(res_sync.status_code, 200)
        self.assertEqual(self.service.options["reasoning_effort"], "low")
        self.assertEqual(res_sync.json()["choices"][0]["message"]["reasoning_content"], "Let me check the workspace.")

        # Validate project opencode.json config points cleanly to Inkling Studio
        from pathlib import Path
        cfg = json.loads((Path(__file__).resolve().parent.parent / "opencode.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["model"], "inkling/inkling-2-mini")
        provider = cfg["provider"]["inkling"]
        self.assertEqual(provider["npm"], "@ai-sdk/openai-compatible")
        self.assertEqual(provider["options"]["baseURL"], "http://127.0.0.1:8297/v1")
        model_cfg = provider["models"]["inkling-2-mini"]
        self.assertTrue(model_cfg["tool_call"])
        self.assertTrue(model_cfg["reasoning"])
        self.assertEqual(model_cfg["interleaved"]["field"], "reasoning_content")

        # Validate notification and applet DOM tools + capability status
        st = self.client.get("/api/status").json()
        self.assertTrue(st["notify"]["available"])
        self.assertEqual(st["notify"]["tool_count"], 5)
        ntools = [t["function"]["name"] for t in self.client.get("/api/notify/tools").json()["tools"]]
        self.assertEqual(
            ntools,
            ["notify_send", "notify_schedule", "notify_list", "notify_update", "notify_cancel"],
        )
        self.assertTrue(st["applets"]["available"])
        self.assertEqual(st["applets"]["tool_count"], 6)
        self.assertGreaterEqual(st["applets"]["preset_count"], 20)
        atools = [t["function"]["name"] for t in self.client.get("/api/applets/tools").json()["tools"]]
        self.assertEqual(
            atools,
            [
                "applet_presets_list",
                "applet_preset_source",
                "applet_action_register",
                "applet_action_run",
                "applet_action_list",
                "applet_action_delete",
            ],
        )
        presets = self.client.get("/api/applets/presets").json()["presets"]
        self.assertGreaterEqual(len(presets), 20)
        timer_preset = self.client.get("/api/applets/presets/timer").json()
        self.assertEqual(timer_preset["id"], "timer")
        self.assertIn("__INKLING_CONFIG__", timer_preset["html"])
        calc_preset = self.client.get("/api/applets/preset/calculator").json()
        self.assertEqual(calc_preset["id"], "calculator")
        self.assertIn("__INKLING_CONFIG__", calc_preset["html"])
        self.assertEqual(self.client.get("/api/applets/presets/nonexistent").status_code, 404)
        self.assertTrue(st["memory"]["available"])
        self.assertEqual(st["memory"]["tool_count"], 3)
        mtools = [t["function"]["name"] for t in self.client.get("/api/memory/tools").json()["tools"]]
        self.assertEqual(mtools, ["memory_list", "memory_save", "memory_delete"])
        self.assertTrue(st["journal"]["available"])
        self.assertEqual(st["journal"]["tool_count"], 3)
        jtools = [t["function"]["name"] for t in self.client.get("/api/journal/tools").json()["tools"]]
        self.assertEqual(jtools, ["journal_list", "journal_save", "journal_delete"])
        self.assertTrue(st["notepad"]["available"])
        self.assertEqual(st["notepad"]["tool_count"], 3)
        np_tools = [t["function"]["name"] for t in self.client.get("/api/notepad/tools").json()["tools"]]
        self.assertEqual(np_tools, ["notepad_list", "notepad_save", "notepad_delete"])
        self.assertTrue(st["stats"]["available"])
        self.assertEqual(st["stats"]["tool_count"], 1)
        st_tools = [t["function"]["name"] for t in self.client.get("/api/stats/tools").json()["tools"]]
        self.assertEqual(st_tools, ["stats_trends"])
        self.assertTrue(st["math"]["available"])
        self.assertEqual(st["math"]["tool_count"], 3)
        self.assertEqual(st["math"]["equation_count"], 25)
        math_tools = [t["function"]["name"] for t in self.client.get("/api/math/tools").json()["tools"]]
        self.assertEqual(math_tools, ["math_calc", "math_equation", "math_python"])

    def test_single_and_multi_image_inputs_with_text(self):
        import base64
        import io
        from PIL import Image
        from inkling_server.engine import InklingEngine
        from inkling_server.settings import LoadSettings

        def make_data_url(color):
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        red_url = make_data_url((220, 30, 30))
        green_url = make_data_url((30, 200, 30))
        blue_url = make_data_url((30, 60, 220))

        # 1. Single image + text over /v1/chat/completions
        res_one = self.client.post("/v1/chat/completions", json={
            "model": "inkling-2-mini",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": red_url}},
                    {"type": "text", "text": "What color is this image?"},
                ],
            }],
        })
        self.assertEqual(res_one.status_code, 200)
        self.assertEqual(len(self.service.messages[0]["content"]), 2)
        self.assertEqual(self.service.messages[0]["content"][0]["type"], "image_url")

        # 2. Multi-image (3 images) + text over /v1/chat/completions
        multi_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": red_url}},
                {"type": "image_url", "image_url": {"url": green_url}},
                {"type": "image_url", "image_url": {"url": blue_url}},
                {"type": "text", "text": "List the 3 colors in order."},
            ],
        }
        res_multi = self.client.post("/v1/chat/completions", json={
            "model": "inkling-2-mini",
            "messages": [multi_msg],
        })
        self.assertEqual(res_multi.status_code, 200)
        self.assertEqual(len(self.service.messages[0]["content"]), 4)

        # 3. Verify InklingEngine._encode_messages decodes all 3 PIL images in order with text
        captured = {}

        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                captured["messages"] = messages
                return {"input_ids": None}

        eng = InklingEngine(LoadSettings())
        eng.processor = FakeProcessor()
        eng._encode_messages([multi_msg], {"reasoning_effort": "low"})
        parts = captured["messages"][0]["content"]
        self.assertEqual(len(parts), 4)
        self.assertEqual([p["type"] for p in parts], ["image", "image", "image", "text"])
        self.assertEqual(parts[0]["image"].getpixel((0, 0)), (220, 30, 30))
        self.assertEqual(parts[1]["image"].getpixel((0, 0)), (30, 200, 30))
        self.assertEqual(parts[2]["image"].getpixel((0, 0)), (30, 60, 220))
        self.assertEqual(parts[3]["text"], "List the 3 colors in order.")

    def test_lan_origin_allowed_and_foreign_origin_rejected(self):
        # Private LAN same-origin requests must succeed
        res_lan = self.client.post(
            "/api/model/load",
            headers={"Origin": "http://192.168.1.50:8297", "Host": "192.168.1.50:8297"},
        )
        self.assertEqual(res_lan.status_code, 200)
        self.assertIn("lan_urls", res_lan.json())

        # GWC Web port 8298 on LAN also allowed
        res_gwc_lan = self.client.post(
            "/api/model/load",
            headers={"Origin": "http://192.168.1.50:8298", "Host": "192.168.1.50:8297"},
        )
        self.assertEqual(res_gwc_lan.status_code, 200)

        # Public foreign website origin must still be rejected with 403
        res_evil = self.client.post(
            "/api/model/load",
            headers={"Origin": "https://evil.example", "Host": "192.168.1.50:8297"},
        )
        self.assertEqual(res_evil.status_code, 403)


if __name__ == "__main__":
    unittest.main()
