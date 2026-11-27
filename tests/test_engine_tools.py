"""Run the generation loop with synthetic logits and the real Inkling tokenizer."""

import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoProcessor

from inkling_server.engine import InklingEngine


class SyntheticModel:
    def __init__(self, tokens, vocab):
        self.tokens = tokens
        self.vocab = vocab
        self.index = 0

    def __call__(self, **kwargs):
        logits = torch.full((1, 1, self.vocab), -100.0)
        logits[0, 0, self.tokens[self.index]] = 100.0
        self.index += 1
        return SimpleNamespace(logits=logits, past_key_values=None)


class EngineToolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = Path(__file__).resolve().parent.parent / "assets" / "inkling-2-mini"
        cls.processor = AutoProcessor.from_pretrained(assets, local_files_only=True)
        cls.tools = [{"type": "function", "function": {"name": "weather", "description": "Get weather",
                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]

    def run_response(self, response, messages):
        processor = self.processor
        tokens = processor.tokenizer.encode(response, add_special_tokens=False)
        engine = InklingEngine(SimpleNamespace(context_length=1024))
        engine.processor = processor
        engine.tokenizer = processor.tokenizer
        engine.model = SyntheticModel(tokens, len(processor.tokenizer))
        options = {"reasoning_effort": "none", "max_tokens": len(tokens), "temperature": 0,
                   "top_p": 1, "tools": self.tools}
        emitted = []
        emitted_reasoning = []
        tensor_to = torch.Tensor.to
        make_tensor = torch.tensor

        def cpu_to(tensor, *args, **kwargs):
            if args and args[0] == "cuda":
                args = ("cpu", *args[1:])
            return tensor_to(tensor, *args, **kwargs)

        def cpu_tensor(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return make_tensor(*args, **kwargs)

        with patch.object(torch.Tensor, "to", cpu_to), patch.object(torch, "tensor", cpu_tensor):
            result = engine.generate(messages, options, emitted.append, threading.Event(), emit_reasoning=emitted_reasoning.append)
        return result, "".join(emitted), "".join(emitted_reasoning)

    def test_tool_call_is_parsed_and_not_emitted_as_text(self):
        response = '<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Paris"}}<|end_message|><|content_model_end_sampling|>'
        result, text, reasoning = self.run_response(response, [{"role": "user", "content": "Weather?"}])
        self.assertEqual(text, "")
        self.assertEqual(reasoning, "")
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "weather")
        self.assertIn("Paris", result["tool_calls"][0]["function"]["arguments"])

    def test_text_after_tool_result(self):
        history = [{"role": "user", "content": "Weather?"},
                   {"role": "assistant", "content": None, "reasoning_content": "Check Paris weather.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}}]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "20 C"}]
        result, text, reasoning = self.run_response('<|message_model|><|content_thinking|>Summarize clearly.<|end_message|><|message_model|><|content_text|>It is 20 C.<|end_message|><|content_model_end_sampling|>', history)
        self.assertEqual(text, "It is 20 C.")
        self.assertEqual(reasoning, "Summarize clearly.")
        self.assertEqual(result["reasoning_content"], "Summarize clearly.")
        self.assertEqual(result["finish_reason"], "stop")


if __name__ == "__main__":
    unittest.main()
