"""Low-energy local wake-word engine for Inkling Studio.

Two-stage pipeline designed for near-zero idle power:
1. Browser AudioWorklet RMS gate suppresses silent frames completely.
2. CPU-only Silero VAD ONNX (~0.12 ms per 32 ms frame, 0% GPU) detects true speech
   segments and end-of-utterance boundaries.
3. Only confirmed speech segments are checked for the wake word (default: "computer")
   via local Nemotron ASR, supporting both single-breath commands ("Computer, set a
   5-minute timer") and two-step commands ("Computer" -> chime -> command).
"""

from __future__ import annotations

import functools
import re
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np


SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32 ms at 16 kHz
FRAME_BYTES = FRAME_SAMPLES * 2
CONTEXT_SAMPLES = 64

_VAD_SESSION_LOCK = threading.Lock()
_VAD_SESSION: Any = None
_VAD_MODEL_PATH: Path | None = None
_VAD_PROBED: bool = False


def find_silero_vad_onnx() -> Path | None:
    """Locate the bundled Silero VAD ONNX model inside the installed silero_vad package."""
    global _VAD_MODEL_PATH, _VAD_PROBED
    if _VAD_PROBED:
        return _VAD_MODEL_PATH
    try:
        import silero_vad

        pkg_dir = Path(silero_vad.__file__).resolve().parent
        for name in ("silero_vad.onnx", "silero_vad_16k_op15.onnx"):
            matches = list(pkg_dir.rglob(name))
            if matches:
                _VAD_MODEL_PATH = matches[0]
                _VAD_PROBED = True
                return _VAD_MODEL_PATH
    except Exception:
        pass
    _VAD_PROBED = True
    return None


def vad_available() -> bool:
    return find_silero_vad_onnx() is not None


def _get_vad_session():
    global _VAD_SESSION
    if _VAD_SESSION is not None:
        return _VAD_SESSION
    with _VAD_SESSION_LOCK:
        if _VAD_SESSION is not None:
            return _VAD_SESSION
        model_path = find_silero_vad_onnx()
        if model_path is None:
            raise RuntimeError("Silero VAD ONNX model is not installed.")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        _VAD_SESSION = ort.InferenceSession(str(model_path), providers=providers, sess_options=opts)
        return _VAD_SESSION


class SileroVadStream:
    """Per-connection streaming Silero VAD running purely on CPU via onnxruntime."""

    def __init__(self, session: Any | None = None) -> None:
        self._session = session or _get_vad_session()
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._pending = bytearray()
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._buf = np.zeros((1, CONTEXT_SAMPLES + FRAME_SAMPLES), dtype=np.float32)
        self._pending.clear()

    def _score_frame(self, frame_bytes: bytes) -> float:
        # Fill pre-allocated contiguous buffer in-place (zero per-frame np.concatenate allocations).
        self._buf[0, CONTEXT_SAMPLES:] = np.frombuffer(frame_bytes, dtype="<i2") * (1.0 / 32768.0)
        out, next_state = self._session.run(
            None,
            {"input": self._buf, "state": self._state, "sr": self._sr},
        )
        self._state = next_state
        self._buf[0, :CONTEXT_SAMPLES] = self._buf[0, -CONTEXT_SAMPLES:]
        return float(out[0, 0])

    def feed(self, pcm16_bytes: bytes) -> list[tuple[bytes, float]]:
        """Feed arbitrary-length 16 kHz mono PCM16 bytes; yield (512-sample frame, speech_prob)."""
        if not pcm16_bytes:
            return []
        self._pending.extend(pcm16_bytes)
        results: list[tuple[bytes, float]] = []
        offset = 0
        total = len(self._pending)
        while offset + FRAME_BYTES <= total:
            frame = bytes(self._pending[offset : offset + FRAME_BYTES])
            offset += FRAME_BYTES
            prob = self._score_frame(frame)
            results.append((frame, prob))
        if offset:
            del self._pending[:offset]
        return results


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw mono 16-bit signed little-endian PCM bytes in a RIFF/WAVE header."""
    data_size = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + pcm_bytes


def _wake_aliases(wake_word: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (wake_word or "computer").strip().lower())
    if not clean:
        clean = "computer"
    aliases = [clean]
    if clean == "computer":
        aliases.extend(["computers", "komputer"])
    elif "inkling" in clean:
        aliases.append(clean.replace("inkling", "inling"))
    return aliases


@functools.lru_cache(maxsize=32)
def _wake_pattern(wake_word: str) -> re.Pattern[str]:
    aliases = _wake_aliases(wake_word)
    escaped = "|".join(re.escape(a) for a in aliases)
    return re.compile(rf"(?i)\b(?:(?:hey|ok|okay)\s+)?(?:{escaped})\b[\s,.:;!?-]*")


_WS_RE = re.compile(r"\s+")
_LEAD_PUNCT_RE = re.compile(r"^[,.:;!?-]+\s*")


def match_wake_word(transcript: str, wake_word: str = "computer") -> tuple[bool, str]:
    """Check if transcript contains the wake word and extract any trailing command.

    Returns (matched, command_text).
    - "Computer, set a 5 minute timer." -> (True, "set a 5 minute timer.")
    - "Computer." -> (True, "")
    - "Hey computer" -> (True, "")
    - "Pass me the coffee." -> (False, "")
    """
    text = _WS_RE.sub(" ", (transcript or "").strip())
    if not text:
        return False, ""
    match = _wake_pattern(wake_word).search(text)
    if not match:
        return False, ""
    # Guard against accidental mid-sentence mentions in long unrelated sentences:
    # allow at most 3 short words before the wake word (e.g. "um hey computer").
    prefix_words = [w for w in _WS_RE.split(text[: match.start()].strip()) if w]
    if len(prefix_words) > 3:
        return False, ""
    trailing = text[match.end() :].strip()
    # Strip leading punctuation leftovers if any.
    trailing = _LEAD_PUNCT_RE.sub("", trailing).strip()
    return True, trailing


class WakeEngineSession:
    """State machine managing low-energy wake listening + hands-free follow-up capture."""

    def __init__(
        self,
        transcribe_fn: Callable[[bytes], Awaitable[dict[str, Any]]],
        *,
        wake_word: str = "computer",
        vad_threshold: float = 0.35,
        vad_stream: SileroVadStream | None = None,
    ) -> None:
        self._transcribe = transcribe_fn
        self.wake_word = (wake_word or "computer").strip() or "computer"
        self.vad_threshold = max(0.15, min(0.90, float(vad_threshold)))
        self._vad = vad_stream or SileroVadStream()

        self.mode: str = "armed"  # "armed" | "followup"
        self._preroll: deque[bytes] = deque(maxlen=16)  # ~512 ms pre-roll
        self._speech_buf = bytearray()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._followup_started_at = 0.0
        self._followup_heard_speech = False

    def configure(self, *, wake_word: str | None = None, vad_threshold: float | None = None) -> None:
        if wake_word is not None and wake_word.strip():
            self.wake_word = wake_word.strip()[:64]
        if vad_threshold is not None:
            self.vad_threshold = max(0.15, min(0.90, float(vad_threshold)))

    def _reset_utterance(self) -> None:
        self._speech_buf.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0

    def cancel_followup(self) -> dict[str, Any]:
        self.mode = "armed"
        self._followup_heard_speech = False
        self._reset_utterance()
        self._preroll.clear()
        self._vad.reset()
        return {"type": "wake.armed", "wake_word": self.wake_word}

    async def process_pcm16(self, pcm16_bytes: bytes) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        frames = self._vad.feed(pcm16_bytes)
        for frame, prob in frames:
            is_speech = prob >= self.vad_threshold
            if self.mode == "armed":
                evt = await self._step_armed(frame, is_speech)
                if evt is not None:
                    events.append(evt)
            else:
                evt = await self._step_followup(frame, is_speech)
                if evt is not None:
                    events.append(evt)
        return events

    async def flush_gate_silence(self) -> list[dict[str, Any]]:
        """Called when the browser RMS gate closes after a burst of sound."""
        if not self._in_speech:
            return []
        if self.mode == "armed":
            evt = await self._finalize_armed_utterance()
            return [evt] if evt is not None else []
        if self._followup_heard_speech:
            evt = await self._finalize_followup_utterance()
            return [evt] if evt is not None else []
        return []

    async def check_timeout(self) -> dict[str, Any] | None:
        """Return a timeout event if follow-up mode waited too long without speech."""
        if self.mode != "followup":
            return None
        elapsed = time.monotonic() - self._followup_started_at
        if not self._followup_heard_speech and elapsed >= 6.0:
            self.mode = "armed"
            self._reset_utterance()
            self._preroll.clear()
            return {"type": "wake.timeout", "wake_word": self.wake_word}
        if self._followup_heard_speech and elapsed >= 15.0:
            return await self._finalize_followup_utterance()
        return None

    async def _step_armed(self, frame: bytes, is_speech: bool) -> dict[str, Any] | None:
        if not self._in_speech:
            self._preroll.append(frame)
            if is_speech:
                self._in_speech = True
                self._speech_frames = 1
                self._silence_frames = 0
                self._speech_buf.clear()
                for pre in self._preroll:
                    self._speech_buf.extend(pre)
            return None

        self._speech_buf.extend(frame)
        if is_speech:
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        # End of utterance (~224 ms trailing silence) or max armed clip (~6 s)
        if self._silence_frames >= 7 or len(self._speech_buf) >= FRAME_BYTES * 190:
            return await self._finalize_armed_utterance()
        return None

    async def _finalize_armed_utterance(self) -> dict[str, Any] | None:
        speech_frames = self._speech_frames
        raw_pcm = bytes(self._speech_buf)
        self._reset_utterance()
        self._preroll.clear()

        # Ignore tiny clicks / pops (< 96 ms of speech)
        if speech_frames < 3 or len(raw_pcm) < FRAME_BYTES * 5:
            return None

        wav = pcm16_to_wav(raw_pcm, SAMPLE_RATE)
        result = await self._transcribe(wav)
        transcript = str(result.get("text") or "").strip()
        if not transcript:
            return None

        matched, command = match_wake_word(transcript, self.wake_word)
        if not matched:
            return {"type": "wake.ignored", "speech_ms": speech_frames * 32, "transcript": transcript}

        if command:
            return {
                "type": "wake.command",
                "wake_word": self.wake_word,
                "transcript": transcript,
                "command": command,
            }

        # Bare wake word ("Computer") -> enter hands-free follow-up capture
        self.mode = "followup"
        self._followup_started_at = time.monotonic()
        self._followup_heard_speech = False
        self._vad.reset()
        return {
            "type": "wake.detected",
            "wake_word": self.wake_word,
            "transcript": transcript,
        }

    async def _step_followup(self, frame: bytes, is_speech: bool) -> dict[str, Any] | None:
        if not self._followup_heard_speech:
            self._preroll.append(frame)
            if is_speech:
                self._followup_heard_speech = True
                self._in_speech = True
                self._speech_frames = 1
                self._silence_frames = 0
                self._speech_buf.clear()
                for pre in self._preroll:
                    self._speech_buf.extend(pre)
                return {"type": "wake.hearing_command"}
            if time.monotonic() - self._followup_started_at >= 6.0:
                self.mode = "armed"
                self._reset_utterance()
                self._preroll.clear()
                return {"type": "wake.timeout", "wake_word": self.wake_word}
            return None

        self._speech_buf.extend(frame)
        if is_speech:
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        # End of follow-up command (~1.2 s trailing silence) or 14 s max
        if self._silence_frames >= 38 or len(self._speech_buf) >= FRAME_BYTES * 440:
            return await self._finalize_followup_utterance()
        return None

    async def _finalize_followup_utterance(self) -> dict[str, Any]:
        raw_pcm = bytes(self._speech_buf)
        self.mode = "armed"
        self._followup_heard_speech = False
        self._reset_utterance()
        self._preroll.clear()
        self._vad.reset()

        if len(raw_pcm) < FRAME_BYTES * 8:
            return {"type": "wake.timeout", "wake_word": self.wake_word}

        wav = pcm16_to_wav(raw_pcm, SAMPLE_RATE)
        result = await self._transcribe(wav)
        transcript = str(result.get("text") or "").strip()
        if not transcript:
            return {"type": "wake.timeout", "wake_word": self.wake_word}

        # If user repeated the wake word before their command, strip it cleanly
        matched, trailing = match_wake_word(transcript, self.wake_word)
        command = trailing if (matched and trailing) else transcript
        return {
            "type": "wake.command",
            "wake_word": self.wake_word,
            "transcript": transcript,
            "command": command,
        }
