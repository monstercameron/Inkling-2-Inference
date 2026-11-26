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
        self.messages = None

    async def stream(self, messages, options):
        self.options = options
        self.messages = messages
        if self.race:
            raise RuntimeError("Load the model before generating a response.")
        if not self.reply_calls:
            yield StreamEvent("token", "Hello")
        yield StreamEvent("done", {"finish_reason": "tool_calls" if self.reply_calls else "stop", "tool_calls": self.reply_calls, "usage": {
            "prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})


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


if __name__ == "__main__":
    unittest.main()
