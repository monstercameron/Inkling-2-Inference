import asyncio
import inspect
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .settings import Settings
from .errors import ModelLoadCancelled
from .system_memory import system_memory


@dataclass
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
        self.state = "unloaded"
        self.error = None
        self._lock = asyncio.Lock()
        self._execution_lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._load_cancel: threading.Event | None = None
        self._unload_requests = 0
        self._load_progress = None

    def _run_exclusive(self, func, *args):
        with self._execution_lock:
            return func(*args)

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
                merged = Settings(load=self.settings.load.model_copy(deep=True),
                                  generation=settings.generation.model_copy(deep=True),
                                  mcp_servers=[s.model_copy(deep=True) for s in settings.mcp_servers])
                self._write_settings_unlocked(json.dumps(merged.model_dump(), indent=2))
                self.settings = merged
                return self.status()
        async with self._lock:
            if self.engine:
                old_settings = self.engine.settings.model_copy(deep=True)
                await asyncio.to_thread(self._run_exclusive, self.engine.update_settings, settings.load)
                try:
                    self._store_settings(settings)
                except Exception:
                    await asyncio.to_thread(self._run_exclusive, self.engine.update_settings, old_settings)
                    raise
            else:
                self._store_settings(settings)
            return self.status()

    async def load(self) -> dict:
        async with self._lock:
            if self.engine:
                raise RuntimeError("Unload the current model before loading it again.")
            self.state = "loading"
            self.error = None
            cancel = threading.Event()
            self._load_cancel = cancel
            self._load_progress = {"stage": "Starting model", "percent": None}

            def report(progress):
                if not cancel.is_set() and self._load_cancel is cancel and self.state == "loading":
                    self._load_progress = dict(progress)
            try:
                load_settings = self.settings.load.model_copy(deep=True)
                worker = asyncio.create_task(asyncio.to_thread(self._run_exclusive, self._load_engine, load_settings, cancel, report))
                try:
                    engine = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancel.set()
                    try:
                        engine = await worker
                    except Exception:
                        pass
                    else:
                        await asyncio.to_thread(self._run_exclusive, engine.unload)
                    self.state = "unloading" if self._unload_requests else "unloaded"
                    raise
                self.engine = engine
                self.state = "unloading" if self._unload_requests else "loaded"
            except ModelLoadCancelled:
                self.state = "unloading" if self._unload_requests else "unloaded"
            except Exception as exc:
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
                        worker = asyncio.create_task(asyncio.to_thread(self._run_exclusive, engine.unload))
                        try:
                            await asyncio.shield(worker)
                        except asyncio.CancelledError:
                            await worker
                            self.state = "unloaded"
                            self.error = None
                            raise
                    except Exception as exc:
                        self.state = "error"
                        self.error = str(exc)
                        raise
                self.state = "unloaded"
                self.error = None
                return self.status()
        finally:
            self._unload_requests -= 1
            if self._unload_requests == 0 and self.engine is not None and self.state == "unloading":
                self.state = "loaded"

    async def stream(self, messages: list[dict], options: dict):
        async with self._lock:
            if not self.engine or self.state != "loaded":
                raise RuntimeError("Load the model before generating a response.")
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
            cancel = threading.Event()
            self._active_cancel = cancel
            engine = self.engine

            def push(kind, data):
                loop.call_soon_threadsafe(queue.put_nowait, StreamEvent(kind, data))

            def run():
                try:
                    params = inspect.signature(engine.generate).parameters
                    if "emit_reasoning" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                        result = self._run_exclusive(
                            lambda: engine.generate(
                                messages,
                                options,
                                lambda token: push("token", token),
                                cancel,
                                emit_reasoning=lambda token: push("reasoning", token),
                            )
                        )
                    else:
                        result = self._run_exclusive(engine.generate, messages, options, lambda token: push("token", token), cancel)
                    push("done", result)
                except Exception as exc:
                    push("error", str(exc))

            task = asyncio.create_task(asyncio.to_thread(run))
            try:
                while True:
                    event = await queue.get()
                    yield event
                    if event.kind in ("done", "error"):
                        break
            finally:
                cancel.set()
                try:
                    await asyncio.shield(task)
                finally:
                    if self._active_cancel is cancel:
                        self._active_cancel = None
