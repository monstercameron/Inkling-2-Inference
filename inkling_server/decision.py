"""Resident local KnowLine decision model, shared by HTTP and MCP."""
import asyncio
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .diagnostics import record
from .settings import DEFAULT_MODELS_DIR

MODEL_ID = "PelaAI/KnowLine-4B-Gen5.5"
MODEL_PATH = Path(os.environ.get("INKLING_DECISION_MODEL_PATH", str(DEFAULT_MODELS_DIR / "KnowLine-4B-Gen5.5")))


class DecisionQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["choice", "noul", "score"]
    instructions: str = Field(default="", max_length=20000)
    criteria: dict[str, Any] | list[Any] | None = None

    @model_validator(mode="after")
    def validate_criteria(self):
        if self.type == "choice" and (not isinstance(self.criteria, dict) or not 2 <= len(self.criteria) <= 255):
            raise ValueError("choice requires 2 to 255 named criteria")
        if self.type == "score" and (not isinstance(self.criteria, list) or not 2 <= len(self.criteria) <= 255):
            raise ValueError("score requires 2 to 255 criteria")
        if self.type == "noul" and self.criteria is not None and not isinstance(self.criteria, dict):
            raise ValueError("noul criteria must be an object")
        return self


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    state: Any
    questions: dict[str, DecisionQuestion] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_state(self):
        import json
        if len(json.dumps(self.state, ensure_ascii=False)) > 200000:
            raise ValueError("state is too large")
        if self.model not in (None, MODEL_ID, "knowline-4b"):
            raise ValueError("unknown decision model")
        return self


class DecisionService:
    def __init__(self, path: Path = MODEL_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._engine = None
        self._loading = False
        self._warm_task: asyncio.Task[Any] | None = None
        self._error = None
        self._installed_cache: tuple[float, bool] | None = None

    def is_loaded(self) -> bool:
        return self._engine is not None

    def is_loading(self) -> bool:
        return self._loading

    def _is_installed(self, *, force: bool = False) -> bool:
        now = time.monotonic()
        cached = self._installed_cache
        if not force and cached is not None and (now - cached[0]) < 10.0:
            return cached[1]
        ok = (
            (self.path / "model.safetensors.index.json").is_file()
            and all((self.path / f"model-0000{i}-of-00002.safetensors").is_file() for i in (1, 2))
            and (self.path / "model-extra-from-base.safetensors").is_file()
        )
        self._installed_cache = (now, ok)
        return ok

    def status(self):
        state = "loaded" if self._engine is not None else ("loading" if self._loading else "unloaded")
        return {"model": MODEL_ID, "installed": self._is_installed(),
                "state": state, "error": self._error}

    def start_background_warm(self) -> bool:
        """Trigger a single non-blocking warm-up task if installed and not already loaded/warming."""
        if self._engine is not None or self._loading or not self._is_installed():
            return False
        if self._warm_task is not None and not self._warm_task.done():
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False

        async def _runner():
            try:
                await self.warm()
            except Exception:
                pass

        self._warm_task = loop.create_task(_runner())
        return True

    def _load(self):
        if self._engine is not None:
            return
        if not self._is_installed(force=True):
            raise RuntimeError("KnowLine is not installed; download the model files before loading it.")
        self._loading = True
        # These are the model publisher's MIT-licensed serving files, installed with the checkpoint.
        sys.path.insert(0, str(self.path))
        try:
            spec = importlib.util.spec_from_file_location("inkling_knowline_server", self.path / "knowline_server.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            from knowline_layout import Layout
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
            backend = module.HF(str(self.path), device="cuda", dtype="bfloat16")
            # Only the final position and candidate label logits are needed. Avoid
            # projecting every prompt token into the full vocabulary.
            def score(text, media, ids):
                if media:
                    raise ValueError("The local decision backend currently supports text only")
                torch = backend.torch
                inputs = torch.tensor([backend.tok.encode(text, add_special_tokens=False)], device=backend.model.device)
                with backend.lock, torch.inference_mode():
                    logits = backend.model(input_ids=inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
                    values = logits[ids].tolist()
                return values, int(inputs.shape[1])
            backend.score = score
            self._engine = module.KnowLine(tokenizer, backend, workers=1, layout=Layout(read_twice=True))
        finally:
            self._loading = False
            sys.path.remove(str(self.path))

    def _run(self, payload: dict):
        with self._lock:
            try:
                self._load()
                start = time.perf_counter()
                answers, usage = self._engine.run(payload["state"], payload["questions"])
                self._error = None
                return {"model": MODEL_ID, "answers": answers, "usage": usage,
                        "inference_ms": round((time.perf_counter() - start) * 1000, 2)}
            except Exception as exc:
                record("ERROR", "decision", "decision.failed", "Decision model operation failed.", error=exc)
                self._error = str(exc)
                raise

    async def decide_validated(self, payload: dict):
        """Run an already-validated DecisionRequest dict without re-validating state JSON."""
        return await asyncio.to_thread(self._run, payload)

    async def decide(self, payload: dict):
        request = DecisionRequest.model_validate(payload)
        return await asyncio.to_thread(self._run, request.model_dump(exclude_none=True))

    def _unload(self):
        with self._lock:
            engine, self._engine = self._engine, None
            if engine is not None:
                engine.pool.shutdown(wait=True)
                del engine
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    async def warm(self):
        # A real prefill also initializes the CUDA kernels before a user request.
        await self.decide({"state": "Ready.", "questions": {"ready": {"type": "noul", "instructions": "Is the system ready?"}}})
        return self.status()

    async def unload(self):
        await asyncio.to_thread(self._unload)
