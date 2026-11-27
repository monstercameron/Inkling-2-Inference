import json
import unittest

from inkling_server.tool_protocol import normalize_message, openai_tool_calls


class ToolProtocolTest(unittest.TestCase):
    def test_history_round_trip(self):
        call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}}
        assistant = normalize_message({"role": "assistant", "content": None, "tool_calls": [call]})
        self.assertEqual(assistant["tool_calls"][0]["function"]["arguments"], {"city": "Paris"})
        self.assertEqual(normalize_message({"role": "tool", "tool_call_id": "call_1", "content": "20 C"})["tool_call_id"], "call_1")
        # OpenCode / AI SDK: empty string or None tool arguments and interleaved reasoning_content
        empty_arg_call = {"id": "call_2", "type": "function", "function": {"name": "todoread", "arguments": ""}}
        none_arg_call = {"id": "call_3", "type": "function", "function": {"name": "status", "arguments": None}}
        interleaved = normalize_message({
            "role": "assistant",
            "content": None,
            "reasoning_content": "Need to read todos first.",
            "tool_calls": [empty_arg_call, none_arg_call],
        })
        self.assertEqual(interleaved["reasoning_content"], "Need to read todos first.")
        self.assertEqual(interleaved["tool_calls"][0]["function"]["arguments"], {})
        self.assertEqual(interleaved["tool_calls"][1]["function"]["arguments"], {})
        with self.assertRaises(ValueError):
            normalize_message({"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": "[]"}}]})

    def test_openai_format_and_undeclared_calls(self):
        tools = [{"type": "function", "function": {"name": "weather"}}]
        parsed = {"tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}}]}
        calls = openai_tool_calls(parsed, tools)
        self.assertTrue(calls[0]["id"].startswith("call_"))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
        with self.assertRaises(ValueError):
            openai_tool_calls(parsed, [])


if __name__ == "__main__":
    unittest.main()
