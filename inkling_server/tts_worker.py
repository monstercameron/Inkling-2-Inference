"""Isolated local Qwen3-TTS HTTP worker for Inkling Studio.

Runs under Inkling Studio's Python environment with PYTHONPATH pointing at
engines/tts-site (transformers==4.57.3 overlay) so Qwen3-TTS coexists cleanly
with Inkling 2 Mini's transformers 5.x without duplicating PyTorch or moving
model weights.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import io
import os
import re
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from .diagnostics import record, RequestDiagnostics
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


SPEAKERS = ("Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee")
LANGUAGES = (
    "Auto",
    "English",
    "Chinese",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
)


def _install_torchaudio_stub_if_missing() -> None:
    """qwen_tts eagerly imports tokenizer_25hz -> torchaudio.compliance.kaldi even for 12Hz checkpoints."""
    try:
        import torchaudio.compliance.kaldi  # noqa: F401
    except ImportError:
        ta = types.ModuleType("torchaudio")
        ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
        comp = types.ModuleType("torchaudio.compliance")
        comp.__spec__ = importlib.machinery.ModuleSpec("torchaudio.compliance", None)
        kaldi = types.ModuleType("torchaudio.compliance.kaldi")
        kaldi.__spec__ = importlib.machinery.ModuleSpec("torchaudio.compliance.kaldi", None)
        ta.compliance = comp
        comp.kaldi = kaldi
        sys.modules.setdefault("torchaudio", ta)
        sys.modules.setdefault("torchaudio.compliance", comp)
        sys.modules.setdefault("torchaudio.compliance.kaldi", kaldi)


def split_speech_chunks(text: str, max_chars: int = 360) -> list[str]:
    """Split longer text into natural sentence-sized chunks for reliable synthesis."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            words = sentence.split(" ")
            part = ""
            for word in words:
                candidate = f"{part} {word}".strip() if part else word
                if len(candidate) > max_chars and part:
                    chunks.append(part)
                    part = word
                else:
                    part = candidate
            if part:
                chunks.append(part)
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    speaker: str = "Ryan"
    language: str = "English"
    instruct: str = Field(default="", max_length=500)
    max_new_tokens: int = Field(default=1024, ge=64, le=4096)


def build_app(model_path: Path) -> FastAPI:
    app = FastAPI(title="Inkling Qwen3-TTS Worker")
    lock = threading.Lock()
    state = {"model": None, "loaded": False, "error": None, "attn": None, "load_seconds": None}

    def load_model() -> None:
        t0 = time.perf_counter()
        _install_torchaudio_stub_if_missing()
        import torch
        from qwen_tts import Qwen3TTSModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for Qwen3-TTS.")
        last_error = None
        loaded = None
        used_attn = None
        for attn_impl in ("sdpa", "eager"):
            try:
                loaded = Qwen3TTSModel.from_pretrained(
                    str(model_path),
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                    attn_implementation=attn_impl,
                    local_files_only=True,
                )
                used_attn = attn_impl
                break
            except Exception as exc:
                last_error = exc
        if loaded is None:
            raise RuntimeError(f"Failed to load Qwen3-TTS: {last_error}") from last_error
        state["model"] = loaded
        state["loaded"] = True
        state["attn"] = used_attn
        state["load_seconds"] = round(time.perf_counter() - t0, 2)
        record("INFO", "tts", "model.loaded", "Qwen3-TTS is ready.", duration_ms=state["load_seconds"] * 1000)

    app.add_middleware(RequestDiagnostics, component="tts")

    @app.on_event("startup")
    def _startup():
        try:
            load_model()
        except Exception as exc:
            state["error"] = str(exc)
            record("ERROR", "tts", "model.load_failed", "Qwen3-TTS could not load its model.", error=exc)
            raise

    @app.get("/health")
    def health():
        return {
            "loaded": state["loaded"],
            "model_path": str(model_path),
            "attn": state["attn"],
            "load_seconds": state["load_seconds"],
            "speakers": list(SPEAKERS),
            "languages": list(LANGUAGES),
            "error": state["error"],
        }

    @app.post("/synthesize")
    def synthesize(req: SynthesizeRequest):
        if not state["loaded"] or state["model"] is None:
            raise HTTPException(status_code=503, detail=state["error"] or "TTS model is not loaded.")
        speaker = req.speaker if req.speaker in SPEAKERS else "Ryan"
        language = req.language if req.language in LANGUAGES else "English"
        chunks = split_speech_chunks(req.text)
        if not chunks:
            raise HTTPException(status_code=400, detail="Text is empty.")
        t0 = time.perf_counter()
        audio_parts: list[np.ndarray] = []
        sample_rate = 24000
        with lock:
            for chunk in chunks:
                wavs, sr = state["model"].generate_custom_voice(
                    text=chunk,
                    language=language,
                    speaker=speaker,
                    instruct=req.instruct or "",
                    max_new_tokens=req.max_new_tokens,
                )
                if wavs and len(wavs[0]) > 0:
                    sample_rate = int(sr)
                    arr = np.asarray(wavs[0], dtype=np.float32)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    audio_parts.append(arr)
        if not audio_parts:
            raise HTTPException(status_code=500, detail="TTS model produced empty audio.")
        if len(audio_parts) == 1:
            combined = audio_parts[0]
        else:
            pause = np.zeros(int(sample_rate * 0.14), dtype=np.float32)
            stitched: list[np.ndarray] = []
            for idx, part in enumerate(audio_parts):
                if idx > 0:
                    stitched.append(pause)
                stitched.append(part)
            combined = np.concatenate(stitched)
        buf = io.BytesIO()
        sf.write(buf, combined, sample_rate, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        elapsed = round(time.perf_counter() - t0, 3)
        duration = round(len(combined) / float(sample_rate), 3)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "X-Audio-Duration": str(duration),
                "X-Sample-Rate": str(sample_rate),
                "X-Elapsed-Seconds": str(elapsed),
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Inkling Studio Qwen3-TTS worker")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    app = build_app(args.model)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
