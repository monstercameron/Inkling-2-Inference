import asyncio
import json
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from inkling_server.errors import ModelLoadCancelled
from inkling_server.service import ModelService


class FakeEngine:
    def __init__(self, settings):
        self.settings = settings
        self.last_metrics = None
        self.started = threading.Event()
        self.release = threading.Event()

    def memory_stats(self):
        return None

    def generate(self, messages, options, emit, cancel):
        self.started.set()
        self.release.wait(5)
        emit("done")
        return {"finish_reason": "stop"}


class ServiceConcurrencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_generation_settings_can_change_during_generation(self):
        service = ModelService()
        with tempfile.TemporaryDirectory() as directory:
            service.settings_path = Path(directory) / "settings.json"
            engine = FakeEngine(service.settings.load.model_copy(deep=True))
            service.engine = engine
            service.state = "loaded"

            async def generate():
                return [event async for event in service.stream([], {})]

            task = asyncio.create_task(generate())
            await asyncio.to_thread(engine.started.wait, 5)
            updated = service.settings.model_copy(deep=True)
            updated.generation.max_tokens = 123
            updated.voice.stt_model_path = "speech-test.gguf"
            updated.search.max_results = 8
            result = await asyncio.wait_for(service.update_settings(updated), 1)
            self.assertEqual(result["settings"]["generation"]["max_tokens"], 123)
            self.assertEqual(result["settings"], updated.model_dump())
            self.assertEqual(json.loads(service.settings_path.read_text()), updated.model_dump())
            engine.release.set()
            events = await task
            self.assertEqual([event.kind for event in events], ["token", "done"])

    async def test_closing_stream_cancels_generation_and_releases_lock(self):
        service = ModelService()

        class CancellableEngine(FakeEngine):
            def generate(self, messages, options, emit, cancel):
                emit("first")
                cancel.wait(5)
                self.started.set()
                return {"finish_reason": "stop"}

        engine = CancellableEngine(service.settings.load.model_copy(deep=True))
        service.engine = engine
        service.state = "loaded"
        stream = service.stream([], {})
        first = await asyncio.wait_for(anext(stream), 2)
        self.assertEqual(first.data, "first")
        await asyncio.wait_for(stream.aclose(), 2)
        self.assertTrue(engine.started.is_set())
        self.assertFalse(service._lock.locked())

    async def test_unload_cancels_active_generation(self):
        service = ModelService()

        class CancellableEngine(FakeEngine):
            def __init__(self, settings):
                super().__init__(settings)
                self.unloaded = False

            def generate(self, messages, options, emit, cancel):
                self.started.set()
                cancel.wait(5)
                return {"finish_reason": "stop"}

            def unload(self):
                self.unloaded = True

        engine = CancellableEngine(service.settings.load.model_copy(deep=True))
        service.engine = engine
        service.state = "loaded"

        async def generate():
            return [event async for event in service.stream([], {})]

        task = asyncio.create_task(generate())
        self.assertTrue(await asyncio.to_thread(engine.started.wait, 2))
        result = await asyncio.wait_for(service.unload(), 2)
        self.assertEqual(result["state"], "unloaded")
        self.assertTrue(engine.unloaded)
        self.assertEqual([event.kind for event in await task], ["done"])

    async def test_unload_cancels_model_load(self):
        service = ModelService()
        started = threading.Event()
        cancelled = threading.Event()

        class LoadingEngine:
            def __init__(self, settings):
                self.settings = settings

            def load(self, cancel):
                self.on_load_progress({"stage": "Loading text weights", "percent": 27.5})
                started.set()
                if cancel.wait(5):
                    cancelled.set()
                    raise ModelLoadCancelled()

            def unload(self):
                pass

        with patch.dict("sys.modules", {"inkling_server.engine": types.SimpleNamespace(InklingEngine=LoadingEngine)}):
            load_task = asyncio.create_task(service.load())
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            self.assertEqual(service.status()["load_progress"], {"stage": "Loading text weights", "percent": 27.5})
            result = await asyncio.wait_for(service.unload(), 2)
            await load_task

        self.assertTrue(cancelled.is_set())
        self.assertEqual(result["state"], "unloaded")
        self.assertIsNone(result["load_progress"])
        self.assertIsNone(service.engine)

    async def test_cancelled_load_request_cleans_up_worker(self):
        service = ModelService()
        started = threading.Event()
        cleaned = threading.Event()

        class LoadingEngine:
            def __init__(self, settings):
                self.settings = settings

            def load(self, cancel):
                started.set()
                cancel.wait(5)
                raise ModelLoadCancelled()

            def unload(self):
                cleaned.set()

        with patch.dict("sys.modules", {"inkling_server.engine": types.SimpleNamespace(InklingEngine=LoadingEngine)}):
            task = asyncio.create_task(service.load())
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)

        self.assertTrue(cleaned.is_set())
        self.assertEqual(service.state, "unloaded")
        self.assertIsNone(service.engine)

    async def test_concurrent_generation_settings_writes_are_atomic(self):
        service = ModelService()
        with tempfile.TemporaryDirectory() as directory:
            service.settings_path = Path(directory) / "settings.json"
            async def save(tokens):
                updated = service.settings.model_copy(deep=True)
                updated.generation.max_tokens = tokens
                return await service.update_settings(updated)

            results = await asyncio.gather(*(save(100 + i) for i in range(16)))
            self.assertEqual(len(results), 16)
            saved = service.settings.model_validate_json(service.settings_path.read_text(encoding="utf-8"))
            self.assertEqual(saved.generation.max_tokens, service.settings.generation.max_tokens)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    async def test_complete_and_coalesced_stream_burst_order(self):
        service = ModelService()

        class BurstEngine(FakeEngine):
            def generate(self, messages, options, emit, cancel, emit_reasoning=None):
                if emit_reasoning is not None:
                    emit_reasoning("think-1")
                    emit_reasoning("think-2")
                for i in range(64):
                    emit(f"tok-{i}")
                return {"finish_reason": "stop", "usage": {"completion_tokens": 64}}

        service.engine = BurstEngine(service.settings.load.model_copy(deep=True))
        service.state = "loaded"

        content, reasoning, result = await service.complete([], {})
        self.assertEqual(reasoning, ["think-1", "think-2"])
        self.assertEqual(content, [f"tok-{i}" for i in range(64)])
        self.assertEqual(result["finish_reason"], "stop")

        events = [ev async for ev in service.stream([], {})]
        self.assertEqual([ev.data for ev in events if ev.kind == "reasoning"], ["think-1", "think-2"])
        self.assertEqual([ev.data for ev in events if ev.kind == "token"], [f"tok-{i}" for i in range(64)])
        self.assertEqual(events[-1].kind, "done")


if __name__ == "__main__":
    unittest.main()
