import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoProcessor

from inkling_server.engine import ASSETS, InklingEngine
from inkling_server.structured import build_tokenizer_data, make_enforcer, validate_format, validate_output


SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "count": {"type": "integer"}},
          "required": ["answer", "count"], "additionalProperties": False}


class StructuredTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(ASSETS, local_files_only=True)
        cls.data = build_tokenizer_data(cls.processor.tokenizer)

    def test_token_constraints_accept_valid_json_and_reject_early_end(self):
        tokenizer = self.processor.tokenizer
        enforcer = make_enforcer(self.data, SCHEMA)
        text = '{"answer":"hello","count":3}'
        sequence = tokenizer.encode(text, add_special_tokens=False)
        prefix = []
        for token in sequence:
            allowed = enforcer.get_allowed_tokens(prefix).allowed_tokens
            self.assertIn(token, allowed)
            self.assertNotIn(tokenizer.eos_token_id, allowed)
            prefix.append(token)
        self.assertIn(tokenizer.eos_token_id, enforcer.get_allowed_tokens(prefix).allowed_tokens)
        self.assertEqual(validate_output(tokenizer.decode(sequence), SCHEMA), {"answer": "hello", "count": 3})

    def test_validation_rejects_bad_formats_and_invalid_output(self):
        with self.assertRaises(ValueError):
            validate_format({"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "object", "$ref": "https://example.com/schema"}}})
        with self.assertRaises(ValueError):
            validate_format({"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "object", "required": "not-a-list"}}})
        with self.assertRaises(ValueError):
            validate_output('{"answer":"hello","count":0}', {**SCHEMA, "properties": {**SCHEMA["properties"], "count": {"type": "integer", "minimum": 1}}})

    def test_validation_rejects_non_json_numbers(self):
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=constant), self.assertRaises(ValueError):
                validate_output('{"number":' + constant + '}', {"type": "object"})

    def test_generation_masks_early_end_and_returns_json(self):
        tokenizer = self.processor.tokenizer
        output = '<|message_model|><|content_text|>{"answer":"hello","count":3}<|end_message|><|content_model_end_sampling|>'
        tokens = tokenizer.encode(output, add_special_tokens=False)
        marker = tokens.index(tokenizer.convert_tokens_to_ids('<|content_text|>'))
        end = tokens.index(tokenizer.convert_tokens_to_ids('<|end_message|>'))

        class Model:
            index = 0
            def __call__(self, **kwargs):
                logits = torch.full((1, 1, len(tokenizer)), -100.0)
                logits[0, 0, tokens[self.index]] = 90.0
                if marker < self.index < end:
                    logits[0, 0, tokenizer.eos_token_id] = 100.0
                self.index += 1
                return SimpleNamespace(logits=logits, past_key_values=None)

        engine = InklingEngine(SimpleNamespace(context_length=1024))
        engine.processor = self.processor
        engine.tokenizer = tokenizer
        engine._json_tokenizer_data = self.data
        engine.model = Model()
        options = {"reasoning_effort": "none", "max_tokens": len(tokens), "temperature": 0, "top_p": 1,
                   "response_format": {"type": "json_schema", "schema": SCHEMA}}
        original_to, original_tensor = torch.Tensor.to, torch.tensor
        def cpu_to(tensor, *args, **kwargs):
            if args and args[0] == 'cuda': args = ('cpu', *args[1:])
            return original_to(tensor, *args, **kwargs)
        def cpu_tensor(*args, **kwargs):
            if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
            return original_tensor(*args, **kwargs)
        chunks = []
        with patch.object(torch.Tensor, 'to', cpu_to), patch.object(torch, 'tensor', cpu_tensor):
            result = engine.generate([{"role": "user", "content": "Respond in JSON"}], options, chunks.append, threading.Event())
        self.assertEqual(result['finish_reason'], 'stop')
        self.assertEqual(json.loads(''.join(chunks)), {"answer": "hello", "count": 3})
        self.assertGreater(len(chunks), 1)


if __name__ == '__main__':
    unittest.main()
