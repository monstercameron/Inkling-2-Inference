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

    def test_cancelled_compaction_preserves_previous_last_metrics(self):
        engine = InklingEngine(SimpleNamespace(context_length=512))
        previous = {"prompt_tokens": 10, "completion_tokens": 5}
        engine.last_metrics = previous
        cancel = threading.Event()
        def cancel_during_summary(messages, summary_options, emit, token_cancel):
            token_cancel.set()
            return {"finish_reason": "stop"}
        encoded = {"input_ids": torch.zeros((1, 30), dtype=torch.long)}
        with patch.object(engine, "generate", side_effect=cancel_during_summary), patch.object(engine, "_encode_messages", return_value=encoded):
            summary, cached = engine._summarize_history([{"role": "user", "content": "Hello"}], {"max_tokens": 64, "reasoning_effort": "none"}, cancel)
        self.assertIsNone(summary)
        self.assertFalse(cached)
        self.assertEqual(engine.last_metrics, previous)

    def test_image_cache_deduplicates_decoding_during_compaction(self):
        import base64
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (4, 4), color="red").save(buf, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        processor = AutoProcessor.from_pretrained(ASSETS, local_files_only=True)
        summary = '<|message_model|><|content_text|>User shared a red image.<|end_message|><|content_model_end_sampling|>'
        answer = '<|message_model|><|content_text|>It was red.<|end_message|><|content_model_end_sampling|>'
        tokens = processor.tokenizer.encode(summary, add_special_tokens=False) + processor.tokenizer.encode(answer, add_special_tokens=False)
        engine = InklingEngine(SimpleNamespace(context_length=512))
        engine.processor = processor
        engine.tokenizer = processor.tokenizer
        engine.model = SyntheticModel(tokens, len(processor.tokenizer))
        messages = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}, {"type": "text", "text": "Look " + "word " * 80}]},
            {"role": "assistant", "content": "Saw it."},
            {"role": "user", "content": "Turn 2 " + "word " * 80},
            {"role": "assistant", "content": "Ok."},
            {"role": "user", "content": "What color?"},
        ]
        options = {"reasoning_effort": "none", "max_tokens": 64, "temperature": 0, "top_p": 1,
                   "context_compaction": True, "compaction_threshold": 0.4, "compaction_keep_turns": 1}
        tensor_to, make_tensor = torch.Tensor.to, torch.tensor
        def cpu_to(tensor, *args, **kwargs):
            return tensor_to(tensor, *(('cpu', *args[1:]) if args and args[0] == 'cuda' else args), **kwargs)
        def cpu_tensor(*args, **kwargs):
            if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
            return make_tensor(*args, **kwargs)
        # Stub vision encoder so pixel_values in summary/initial prompt work on CPU.
        engine.vision = lambda pv, grid: SimpleNamespace(pooler_output=torch.zeros((int((processor.tokenizer.convert_tokens_to_ids("<|unused_200054|>") is not None) * 4), 1)))
        # Avoid invoking vision path by dropping pixel_values after decoding the image via _load_image.
        original_encode = engine._encode_messages
        def text_only_encode(msgs, opts):
            out = original_encode(msgs, opts)
            out.pop("pixel_values", None)
            out.pop("image_grid_thw", None)
            return out
        output = []
        with patch.object(torch.Tensor, 'to', cpu_to), patch.object(torch, 'tensor', cpu_tensor), \
             patch.object(engine, '_encode_messages', side_effect=text_only_encode), \
             patch("inkling_server.engine.Image.open", wraps=Image.open) as open_image:
            result = engine.generate(messages, options, output.append, threading.Event())
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(open_image.call_count, 1)
        self.assertIsNone(engine._active_image_cache)


if __name__ == '__main__':
    unittest.main()
