"""Exercise the actual Inkling template and response parser without loading weights."""

import unittest
from pathlib import Path

from transformers import AutoProcessor

from inkling_server.tool_protocol import normalize_message, openai_tool_calls


class InklingToolTemplateTest(unittest.TestCase):
    def test_tool_call_and_result_round_trip(self):
        assets = Path(__file__).resolve().parent.parent / "assets" / "inkling-2-mini"
        processor = AutoProcessor.from_pretrained(assets, local_files_only=True)
        tools = [{"type": "function", "function": {"name": "weather", "description": "Get weather",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        prompt = processor.apply_chat_template([{"role": "user", "content": "Weather in Paris?"}],
                                               tools=tools, reasoning_effort="none", tokenize=False,
                                               add_generation_prompt=True)
        self.assertIn("tool_declare", prompt)
        output = '<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Paris"}}<|end_message|><|content_model_end_sampling|>'
        tokens = processor.tokenizer.encode(output, add_special_tokens=False)
        parsed = processor.parse_response(tokens, prefix=prompt, tools=tools)
        calls = openai_tool_calls(parsed, tools)
        assistant = normalize_message({"role": "assistant", "content": None, "tool_calls": calls})
        result = normalize_message({"role": "tool", "tool_call_id": calls[0]["id"], "content": "20 C"})
        followup = processor.apply_chat_template([{"role": "user", "content": "Weather in Paris?"}, assistant, result],
                                                tools=tools, reasoning_effort="none", tokenize=False,
                                                add_generation_prompt=True)
        self.assertIn('<|message_tool|>weather<|content_text|>20 C', followup)
        self.assertIn('"city":"Paris"', followup)


if __name__ == "__main__":
    unittest.main()
