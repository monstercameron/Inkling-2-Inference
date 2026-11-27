import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextvars
import inspect
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .settings import Settings
from .diagnostics import record
from .errors import ModelLoadCancelled, error_message
from .extensions import registry
from .system_memory import system_memory


@dataclass(slots=True)
class StreamEvent:
    kind: str
    data: Any


class ModelService:
    """Own the model and serialize model operations on its CUDA context."""

    def __init__(self) -> None:
        self.settings_path = Path(__file__).resolve().parent.parent / "settings.json"
        try:
            self.settings = Settings.model_validate_json(self.settings_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.settings = Settings()
        self.engine = None
        self.active_model_id: str | None = None
        self.state = "unloaded"
        self.error = None
        self._lock = asyncio.Lock()
        self._execution_lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._load_cancel: threading.Event | None = None
        self._unload_requests = 0
        self._load_progress = None
        self._engine_supports_reasoning_cache: tuple[int, bool] | None = None
        # Dedicated single-thread executor pins all CUDA load/generate/unload work to one OS thread
        # so inference never queues behind file/search/memory threads on the default pool.
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-gpu")

    def is_busy(self) -> bool:
        """Return True while the LLM is loading, unloading, or actively generating."""
        return self._lock.locked() or self._active_cancel is not None

    def _run_exclusive(self, func, *args):
        with self._execution_lock:
            return func(*args)

    def _run_on_gpu(self, func, *args):
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._gpu_executor, contextvars.copy_context().run, self._run_exclusive, func, *args)

    def _supports_reasoning(self, engine) -> bool:
        cached = self._engine_supports_reasoning_cache
        if cached is not None and cached[0] == id(engine):
            return cached[1]
        params = inspect.signature(engine.generate).parameters
        supports = "emit_reasoning" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        self._engine_supports_reasoning_cache = (id(engine), supports)
        return supports

    @staticmethod
    def _load_engine(settings, cancel, progress=None):
        if cancel.is_set():
            raise ModelLoadCancelled("Model loading was cancelled.")
        from .engine import InklingEngine

        if cancel.is_set():
            raise ModelLoadCancelled("Model loading was cancelled.")
        engine = InklingEngine(settings)
        engine.on_load_progress = progress
        try:
            engine.load(cancel)
        except BaseException:
            engine.unload()
            raise
        return engine

    def status(self) -> dict:
        return {
            "state": self.state,
            "active_model": self.active_model_id or registry.default_model_id(),
            "error": self.error,
            "settings": self.settings.model_dump(),
            "loaded_settings": self.engine.settings.model_dump() if self.engine else None,
            "gpu_memory": self.engine.memory_stats() if self.engine else None,
            "system_memory": system_memory(),
            "last_generation": self.engine.last_metrics if self.engine else None,
            "load_progress": self._load_progress.copy() if self._load_progress else None,
        }

    def _write_settings_unlocked(self, payload: str):
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=self.settings_path.stem + ".", suffix=".tmp",
                                        dir=self.settings_path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, self.settings_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _store_settings(self, settings: Settings):
        payload = json.dumps(settings.model_dump(), indent=2)
        with self._settings_lock:
            self._write_settings_unlocked(payload)
            self.settings = settings

    async def update_settings(self, settings: Settings) -> dict:
        # Generation options are captured per request and can change while a request runs.
        with self._settings_lock:
            if settings.load == self.settings.load:
                merged = settings.model_copy(deep=True)
                self._write_settings_unlocked(json.dumps(merged.model_dump(), indent=2))
                self.settings = merged
                return self.status()
        async with self._lock:
            if self.engine:
                old_settings = self.engine.settings.model_copy(deep=True)
                await self._run_on_gpu(self.engine.update_settings, settings.load)
                try:
                    self._store_settings(settings)
                except Exception:
                    await self._run_on_gpu(self.engine.update_settings, old_settings)
                    raise
            else:
                self._store_settings(settings)
            return self.status()

    async def load(self, model_id: str | None = None) -> dict:
        async with self._lock:
            if self.engine:
                raise RuntimeError("Unload the current model before loading it again.")
            adapter = registry.get_model(model_id) if model_id is not None else None
            if model_id is not None and adapter is None:
                raise ValueError(f"Unknown model adapter: {model_id}")
            target_model = adapter.id if adapter is not None else registry.default_model_id()
            loader_fn = adapter.loader if adapter is not None else self._load_engine
            record("INFO", "inference", "model.loading", f"Loading model '{target_model}'.")
            self.state = "loading"
            self.error = None
            cancel = threading.Event()
            self._load_cancel = cancel
            self._load_progress = {"stage": f"Starting {target_model}", "percent": None}

            def report(progress):
                if not cancel.is_set() and self._load_cancel is cancel and self.state == "loading":
                    self._load_progress = dict(progress)
            try:
                load_settings = self.settings.load.model_copy(deep=True)
                worker = asyncio.ensure_future(self._run_on_gpu(loader_fn, load_settings, cancel, report))
                try:
                    engine = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancel.set()
                    try:
                        engine = await worker
                    except Exception:
                        pass
                    else:
                        await self._run_on_gpu(engine.unload)
                    self.state = "unloading" if self._unload_requests else "unloaded"
                    raise
                record("INFO", "inference", "model.loaded", f"Model '{target_model}' load completed.")
                self.engine = engine
                self.active_model_id = target_model
                self.state = "unloading" if self._unload_requests else "loaded"
            except ModelLoadCancelled:
                self.state = "unloading" if self._unload_requests else "unloaded"
            except Exception as exc:
                record("ERROR", "inference", "model.load_failed", "Could not load the configured model.", error=exc,
                       hint="Inspect checkpoint availability, runtime dependencies and available GPU memory.")
                self.state = "error"
                self.error = str(exc)
                raise
            finally:
                if self._load_cancel is cancel:
                    self._load_cancel = None
                    self._load_progress = None
            return self.status()

    async def unload(self) -> dict:
        # Signal the worker before waiting for the generation lock. This lets an
        # in-flight prefill or decode stop at its next cancellation check.
        self._unload_requests += 1
        try:
            if self.state in ("loaded", "loading"):
                self.state = "unloading"
            if self._active_cancel is not None:
                self._active_cancel.set()
            if self._load_cancel is not None:
                self._load_cancel.set()
            async with self._lock:
                if self.engine:
                    self.state = "unloading"
                    engine, self.engine = self.engine, None
                    try:
                        worker = asyncio.ensure_future(self._run_on_gpu(engine.unload))
                        try:
                            await asyncio.shield(worker)
                        except asyncio.CancelledError:
                            await worker
                            self.state = "unloaded"
                            self.error = None
                            raise
                    except Exception as exc:
                        record("ERROR", "inference", "model.unload_failed", "Could not release the model.", error=exc)
                        self.state = "error"
                        self.error = str(exc)
                        raise
                self.state = "unloaded"
                self.active_model_id = None
                self.error = None
                return self.status()
        finally:
            self._unload_requests -= 1
            if self._unload_requests == 0 and self.engine is not None and self.state == "unloading":
                self.state = "loaded"

    async def complete(self, messages: list[dict], options: dict) -> tuple[list[str], list[str], dict]:
        """Fast non-streaming generation path: zero per-token event-loop wakeups or queue allocations."""
        async with self._lock:
            if not self.engine or self.state != "loaded":
                raise RuntimeError("Load the model before generating a response.")
            cancel = threading.Event()
            self._active_cancel = cancel
            engine = self.engine
            content: list[str] = []
            reasoning: list[str] = []

            def run():
                if self._supports_reasoning(engine):
                    return engine.generate(
                        messages, options, content.append, cancel, emit_reasoning=reasoning.append,
                    )
                return engine.generate(messages, options, content.append, cancel)

            worker = asyncio.ensure_future(self._run_on_gpu(run))
            try:
                result = await asyncio.shield(worker)
                return content, reasoning, result
            except BaseException:
                cancel.set()
                try:
                    await asyncio.shield(worker)
                except Exception:
                    pass
                raise
            finally:
                if self._active_cancel is cancel:
                    self._active_cancel = None

    async def stream(self, messages: list[dict], options: dict):
        async with self._lock:
            if not self.engine or self.state != "loaded":
                raise RuntimeError("Load the model before generating a response.")
            loop = asyncio.get_running_loop()
            buf: deque[StreamEvent] = deque()
            buf_lock = threading.Lock()
            waiter: asyncio.Future | None = None
            notified = False
            cancel = threading.Event()
            self._active_cancel = cancel
            engine = self.engine

            def wake_consumer():
                nonlocal waiter, notified
                with buf_lock:
                    notified = False
                w = waiter
                if w is not None and not w.done():
                    waiter = None
                    w.set_result(None)

            def push(kind: str, data: Any):
                nonlocal notified
                ev = StreamEvent(kind, data)
                with buf_lock:
                    buf.append(ev)
                    should_notify = not notified
                    if should_notify:
                        notified = True
                if should_notify:
                    loop.call_soon_threadsafe(wake_consumer)

            def push_token(token: str):
                push("token", token)

            def push_reasoning(token: str):
                push("reasoning", token)

            def run():
                try:
                    if self._supports_reasoning(engine):
                        result = engine.generate(
                            messages, options, push_token, cancel, emit_reasoning=push_reasoning,
                        )
                    else:
                        result = engine.generate(messages, options, push_token, cancel)
                    push("done", result)
                except Exception as exc:
                    record("ERROR", "inference", "generation.failed", "Token generation stopped before completion.", error=exc,
                           hint="Check the model state and the failing inference frame.")
                    push("error", error_message(exc))

            task = asyncio.ensure_future(self._run_on_gpu(run))
            try:
                while True:
                    # Fast user-space drain without yielding to IOCP/selector when items are already buffered.
                    while True:
                        with buf_lock:
                            if buf:
                                event = buf.popleft()
                            else:
                                event = None
                                if waiter is None or waiter.done():
                                    waiter = loop.create_future()
                                cur_waiter = waiter
                        if event is None:
                            break
                        yield event
                        if event.kind in ("done", "error"):
                            return
                    await cur_waiter
            finally:
                cancel.set()
                try:
                    await asyncio.shield(task)
                finally:
                    if self._active_cancel is cancel:
                        self._active_cancel = None
