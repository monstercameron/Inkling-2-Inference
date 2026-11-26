import copy
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoProcessor

from inkling_server.compaction import compaction_plan
from inkling_server.engine import ASSETS, InklingEngine
from tests.test_engine_tools import SyntheticModel


class CompactionPlanTest(unittest.TestCase):
    def test_keeps_instructions_recent_turns_and_complete_tool_exchange(self):
        messages = [{"role": "system", "content": "Follow the user's preferences."},
                    {"role": "user", "content": "Old"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
                    {"role": "tool", "tool_call_id": "1", "content": "result"},
                    {"role": "assistant", "content": "Done"},
                    {"role": "user", "content": "Recent"},
                    {"role": "assistant", "content": "Reply"},
                    {"role": "user", "content": "Latest"}]
        prefix, older, recent = compaction_plan(messages, 2)
        self.assertEqual(prefix, messages[:1])
        self.assertEqual(older, messages[1:5])
        self.assertEqual(recent, messages[5:])
        self.assertIsNone(compaction_plan(messages, 3))

    def test_preserves_messages_before_intermediate_system_instruction(self):
        messages = [{"role": "user", "content": "A"}, {"role": "system", "content": "New rule"},
                    {"role": "user", "content": "B"}, {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "C"}]
        prefix, older, recent = compaction_plan(messages, 1)
        self.assertEqual(prefix, messages[:2])
        self.assertEqual(older, messages[2:4])
        self.assertEqual(recent, messages[4:])

    def test_summary_cache_and_incomplete_summary(self):
        engine = InklingEngine(SimpleNamespace(context_length=512))
        older = [{"role": "user", "content": "Remember orchids"}, {"role": "assistant", "content": "Okay"}]
        options = {"max_tokens": 64, "reasoning_effort": "none"}
        calls = []
        def summarize(messages, summary_options, emit, cancel):
            calls.append(messages)
            emit("User likes orchids.")
            return {"finish_reason": "stop"}
        encoded = {"input_ids": torch.zeros((1, 30), dtype=torch.long)}
        with patch.object(engine, "generate", side_effect=summarize), patch.object(engine, "_encode_messages", return_value=encoded):
            self.assertEqual(engine._summarize_history(older, options, threading.Event()), ("User likes orchids.", False))
            self.assertEqual(engine._summarize_history(older, options, threading.Event()), ("User likes orchids.", True))
            extended = older + [{"role": "user", "content": "Also roses"}]
            engine._summarize_history(extended, options, threading.Event())
        self.assertEqual(len(calls), 2)
        self.assertIn("User likes orchids.", calls[-1][1]["content"])
        self.assertEqual(calls[-1][2]["content"], "Also roses")
        with patch.object(engine, "generate", return_value={"finish_reason": "length"}), patch.object(engine, "_encode_messages", return_value=encoded):
            with self.assertRaises(ValueError):
                engine._summarize_history([{"role": "user", "content": "New history"}], options, threading.Event())

    def test_long_history_is_summarized_in_complete_turn_chunks(self):
        engine = InklingEngine(SimpleNamespace(context_length=512))
        older = [{"role": "user", "content": f"Turn {i}"} for i in range(5)]
        prompts = []
        def encode(messages, options):
            return {"input_ids": torch.zeros((1, 100 * len(messages)), dtype=torch.long)}
        def summarize(messages, options, emit, cancel):
            prompts.append(messages)
            emit(f"Summary {len(prompts)}")
            return {"finish_reason": "stop"}
        with patch.object(engine, "_encode_messages", side_effect=encode), patch.object(engine, "generate", side_effect=summarize):
            summary, cached = engine._summarize_history(older, {"max_tokens": 100, "reasoning_effort": "none"}, threading.Event())
        self.assertFalse(cached)
        self.assertEqual(summary, 'Summary 4')
        self.assertEqual(len(prompts), 4)
        self.assertIn('Summary 1', prompts[1][1]['content'])


class CompactionEngineTest(unittest.TestCase):
    def test_summarizes_then_generates_without_changing_saved_messages(self):
        processor = AutoProcessor.from_pretrained(ASSETS, local_files_only=True)
        summary = '<|message_model|><|content_text|>Alice likes orchids.<|end_message|><|content_model_end_sampling|>'
        answer = '<|message_model|><|content_text|>I remember orchids.<|end_message|><|content_model_end_sampling|>'
        tokens = processor.tokenizer.encode(summary, add_special_tokens=False) + processor.tokenizer.encode(answer, add_special_tokens=False)
        engine = InklingEngine(SimpleNamespace(context_length=512))
        engine.processor = processor
        engine.tokenizer = processor.tokenizer
        engine.model = SyntheticModel(tokens, len(processor.tokenizer))
        messages = [{"role": "system", "content": "Be helpful"}]
        for i in range(6):
            messages.extend([{"role": "user", "content": f"Turn {i}: " + "garden flower " * 20},
                             {"role": "assistant", "content": "Noted."}])
        messages.append({"role": "user", "content": "What do I like?"})
        original = copy.deepcopy(messages)
        options = {"reasoning_effort": "none", "max_tokens": 100, "temperature": 0, "top_p": 1,
                   "context_compaction": True, "compaction_threshold": .5, "compaction_keep_turns": 2}
        tensor_to, make_tensor = torch.Tensor.to, torch.tensor
        def cpu_to(tensor, *args, **kwargs):
            return tensor_to(tensor, *(('cpu', *args[1:]) if args and args[0] == 'cuda' else args), **kwargs)
        def cpu_tensor(*args, **kwargs):
            if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
            return make_tensor(*args, **kwargs)
        output = []
        with patch.object(torch.Tensor, 'to', cpu_to), patch.object(torch, 'tensor', cpu_tensor), patch.object(engine, '_encode_messages', wraps=engine._encode_messages) as encode:
            result = engine.generate(messages, options, output.append, threading.Event())
        self.assertEqual(''.join(output), 'I remember orchids.')
        self.assertEqual(result['finish_reason'], 'stop')
        self.assertEqual(messages, original)
        self.assertGreater(engine.last_metrics['context_compaction']['summarized_messages'], 0)
        self.assertTrue(any('Alice likes orchids.' in str(call.args[0]) for call in encode.call_args_list))


if __name__ == '__main__':
    unittest.main()
