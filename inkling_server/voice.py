"""Local Voice (STT + multi-engine TTS) manager for Inkling Studio.

Supports:
- STT: NVIDIA Nemotron streaming ASR GGUF (linked in place) via native CUDA NeMo-Speech.cpp in engines/nemo-speech/
- TTS Engine 1 ("magpie"): NVIDIA MagpieTTS 357M + NanoCodec on native CUDA C++ (~15x realtime!)
- TTS Engine 2 ("kokoro"): Kokoro-82M ONNX on CPU (0 GB VRAM, 54 voices, ~2.2x realtime!)
- TTS Engine 3 ("qwen3"):  Qwen3-TTS-12Hz-1.7B-CustomVoice (linked in place) via isolated engines/tts-site overlay
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import io
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import httpx
import soundfile as sf

from .settings import (
    KOKORO_VOICES,
    MAGPIE_LANGUAGES,
    MAGPIE_VOICES,
    TTS_LANGUAGES,
    TTS_SPEAKERS,
    VoiceSettings,
)
from .wake import vad_available


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NEMO_EXE = REPO_ROOT / "engines" / "nemo-speech" / "nemo-speech.exe"
DEFAULT_NEMO_INDEX = REPO_ROOT / "engines" / "nemo-speech" / "share" / "nemo-speech" / "model-index.json"
DEFAULT_TTS_SITE = REPO_ROOT / "engines" / "tts-site"
DEFAULT_KOKORO_DIR = REPO_ROOT / "engines" / "kokoro"
DEFAULT_NEMO_MODELS_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "NeMoSpeech" / "models"
TTS_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "speech_tokenizer/config.json",
    "speech_tokenizer/model.safetensors",
)
MAX_AUDIO_BYTES = 32 * 1024 * 1024
MAX_SPEECH_CHARS = 3500

VOICE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "voice_list",
            "description": "List all available local TTS engines (magpie, kokoro, qwen3), their voices, active engine/voice, and speed settings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "engine": {
                        "type": "string",
                        "enum": ["magpie", "kokoro", "qwen3"],
                        "description": "Optional TTS engine filter.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "voice_set",
            "description": "Change Inkling's spoken TTS voice, TTS engine (magpie, kokoro, qwen3), and/or speech speed. Changes apply immediately to both thinking cues and spoken replies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "engine": {
                        "type": "string",
                        "enum": ["magpie", "kokoro", "qwen3"],
                        "description": "Optional TTS engine to switch to. If omitted and a voice name uniquely belongs to one engine, that engine is selected automatically.",
                    },
                    "voice": {
                        "type": "string",
                        "description": "Voice/speaker name (e.g. Aria, Jason, John, Leo, Sofia for magpie; af_heart, af_bella, am_michael, bf_emma for kokoro; Ryan, Serena, Vivian for qwen3).",
                    },
                    "speed": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 2.0,
                        "description": "Optional playback/speech speed multiplier (0.5 to 2.0).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
]


class _WindowsJob:
    """Attach child engine processes to a Windows Job Object with KILL_ON_JOB_CLOSE."""

    def __init__(self) -> None:
        self.handle = None
        if os.name != "nt":
            return
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_ulonglong)
                for name in ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")
            ]

        class BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("process_time", ctypes.c_longlong),
                ("job_time", ctypes.c_longlong),
                ("flags", wintypes.DWORD),
                ("min_working_set", ctypes.c_size_t),
                ("max_working_set", ctypes.c_size_t),
                ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("priority_class", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD),
            ]

        class EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [
                ("basic", BASIC_LIMIT),
                ("io", IO_COUNTERS),
                ("process_memory_limit", ctypes.c_size_t),
                ("job_memory_limit", ctypes.c_size_t),
                ("peak_process_memory", ctypes.c_size_t),
                ("peak_job_memory", ctypes.c_size_t),
            ]

        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self._kernel.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel.CloseHandle.restype = wintypes.BOOL

        handle = self._kernel.CreateJobObjectW(None, None)
        if not handle:
            return
        info = EXTENDED_LIMIT()
        info.basic.flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self._kernel.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self._kernel.CloseHandle(handle)
            return
        self.handle = handle

    def add(self, process: subprocess.Popen[Any]) -> None:
        if self.handle and getattr(process, "_handle", None):
            self._kernel.AssignProcessToJobObject(self.handle, ctypes.c_void_p(int(process._handle)))

    def close(self) -> None:
        if self.handle:
            try:
                self._kernel.CloseHandle(self.handle)
            except Exception:
                pass
            self.handle = None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ("", "thousand", "million", "billion", "trillion")
_ORDINAL_IRREGULAR = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_CURRENCY_INFO: dict[str, tuple[str, str, str | None, str | None]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", None, None),
}
_SCALE_SUFFIX_WORDS = {"k": "thousand", "m": "million", "b": "billion", "t": "trillion"}


def _under_thousand_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]}-{_ONES[rem]}"
    hundreds, rem = divmod(n, 100)
    head = f"{_ONES[hundreds]} hundred"
    if rem == 0:
        return head
    return f"{head} and {_under_thousand_to_words(rem)}"


def int_to_spoken_words(n: int) -> str:
    """Convert an integer (up to trillions) into natural spoken English words."""
    if n == 0:
        return "zero"
    if n < 0:
        return f"minus {int_to_spoken_words(-n)}"
    if n >= 10**15:
        return " ".join(_ONES[int(ch)] for ch in str(n))
    parts: list[str] = []
    scale_idx = 0
    rem = n
    while rem > 0:
        rem, chunk = divmod(rem, 1000)
        if chunk:
            chunk_words = _under_thousand_to_words(chunk)
            scale = _SCALES[scale_idx]
            parts.append(f"{chunk_words} {scale}".strip())
        scale_idx += 1
    parts.reverse()
    if len(parts) >= 2 and (n % 1000) < 100 and (n % 1000) > 0:
        return " ".join(parts[:-1]) + " and " + parts[-1]
    return " ".join(parts)


def _decimal_to_spoken_words(int_str: str, frac_str: str, *, negative: bool = False) -> str:
    prefix = "minus " if negative else ""
    whole = int_to_spoken_words(int(int_str.replace(",", "")))
    digits = " ".join(_ONES[int(ch)] for ch in frac_str)
    return f"{prefix}{whole} point {digits}"


def _ordinal_to_spoken_words(n: int) -> str:
    base = int_to_spoken_words(n)
    if "-" in base:
        head, tail = base.rsplit("-", 1)
        sep = "-"
    elif " " in base:
        head, tail = base.rsplit(" ", 1)
        sep = " "
    else:
        head, tail, sep = "", base, ""
    if tail in _ORDINAL_IRREGULAR:
        ord_tail = _ORDINAL_IRREGULAR[tail]
    elif tail.endswith("y"):
        ord_tail = tail[:-1] + "ieth"
    else:
        ord_tail = tail + "th"
    return f"{head}{sep}{ord_tail}" if head else ord_tail


_CURRENCY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<neg>-)?(?P<sym>[$€£¥])(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?(?P<scale>[KkMmBbTt])?(?![A-Za-z0-9_])"
)
_PERCENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<neg>-)?(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?%"
)
_TIME_RE = re.compile(
    r"(?<![A-Za-z0-9_:])(?P<hour>[01]?\d|2[0-3]):(?P<minute>[0-5]\d)(?P<ampm>\s*[AaPp]\.?[Mm]\.?)?(?![A-Za-z0-9_:])"
)
_ORDINAL_RE = re.compile(r"(?<![A-Za-z0-9_-])(?P<num>\d{1,6})(?P<suf>st|nd|rd|th)(?![A-Za-z0-9_])", re.IGNORECASE)
_RANGE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?P<a>\d{1,3}(?:,\d{3})+|\d+)\s*[-–—]\s*(?P<b>\d{1,3}(?:,\d{3})+|\d+)(?![A-Za-z0-9_.-])"
)
_SCALE_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?P<neg>-)?(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?(?P<scale>[MBT])(?![A-Za-z0-9_])"
)
_PLAIN_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?P<neg>(?:(?<=^)|(?<=[\s(\[\"']))-)?(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?(?![A-Za-z0-9_/]|(?:\.\d))"
)


def spell_out_numbers_for_speech(text: str) -> str:
    """Convert numeric literals, currency amounts, percentages, times, and ordinals into spoken English words for TTS."""
    if not text or not any(ch.isdigit() for ch in text):
        return text

    def _repl_currency(m: re.Match[str]) -> str:
        neg = bool(m.group("neg"))
        sym = m.group("sym")
        whole_str = m.group("whole")
        frac_str = m.group("frac")
        scale = m.group("scale")
        singular, plural, sub_sing, sub_plur = _CURRENCY_INFO[sym]
        prefix = "minus " if neg else ""
        if scale:
            scale_word = _SCALE_SUFFIX_WORDS[scale.lower()]
            if frac_str:
                num_words = _decimal_to_spoken_words(whole_str, frac_str)
            else:
                num_words = int_to_spoken_words(int(whole_str.replace(",", "")))
            return f"{prefix}{num_words} {scale_word} {plural}"
        whole_val = int(whole_str.replace(",", ""))
        if frac_str is not None and sub_sing and sub_plur and len(frac_str) <= 2:
            cents_val = int(frac_str.ljust(2, "0"))
            if whole_val == 0 and cents_val > 0:
                c_unit = sub_sing if cents_val == 1 else sub_plur
                return f"{prefix}{int_to_spoken_words(cents_val)} {c_unit}"
            w_unit = singular if whole_val == 1 else plural
            if cents_val == 0:
                return f"{prefix}{int_to_spoken_words(whole_val)} {w_unit}"
            c_unit = sub_sing if cents_val == 1 else sub_plur
            return f"{prefix}{int_to_spoken_words(whole_val)} {w_unit} and {int_to_spoken_words(cents_val)} {c_unit}"
        if frac_str is not None:
            return f"{_decimal_to_spoken_words(whole_str, frac_str, negative=neg)} {plural}"
        w_unit = singular if whole_val == 1 else plural
        return f"{prefix}{int_to_spoken_words(whole_val)} {w_unit}"

    def _repl_percent(m: re.Match[str]) -> str:
        neg = bool(m.group("neg"))
        whole_str = m.group("whole")
        frac_str = m.group("frac")
        if frac_str is not None:
            return f"{_decimal_to_spoken_words(whole_str, frac_str, negative=neg)} percent"
        prefix = "minus " if neg else ""
        return f"{prefix}{int_to_spoken_words(int(whole_str.replace(',', '')))} percent"

    def _repl_time(m: re.Match[str]) -> str:
        hour = int(m.group("hour"))
        minute = int(m.group("minute"))
        ampm = (m.group("ampm") or "").strip()
        hour_words = int_to_spoken_words(hour)
        if minute == 0:
            if ampm:
                return f"{hour_words} {ampm}"
            return f"{hour_words} o'clock"
        min_words = f"oh {_ONES[minute]}" if minute < 10 else int_to_spoken_words(minute)
        return f"{hour_words} {min_words} {ampm}".strip()

    def _repl_ordinal(m: re.Match[str]) -> str:
        num = int(m.group("num"))
        if num == 0:
            return m.group(0)
        return _ordinal_to_spoken_words(num)

    def _repl_range(m: re.Match[str]) -> str:
        a = int(m.group("a").replace(",", ""))
        b = int(m.group("b").replace(",", ""))
        if a >= 10**12 or b >= 10**12:
            return m.group(0)
        return f"{int_to_spoken_words(a)} to {int_to_spoken_words(b)}"

    def _repl_scale_num(m: re.Match[str]) -> str:
        neg = bool(m.group("neg"))
        whole_str = m.group("whole")
        frac_str = m.group("frac")
        scale_word = _SCALE_SUFFIX_WORDS[m.group("scale").lower()]
        if frac_str is not None:
            return f"{_decimal_to_spoken_words(whole_str, frac_str, negative=neg)} {scale_word}"
        prefix = "minus " if neg else ""
        return f"{prefix}{int_to_spoken_words(int(whole_str.replace(',', '')))} {scale_word}"

    def _repl_plain_num(m: re.Match[str]) -> str:
        neg = bool(m.group("neg"))
        whole_str = m.group("whole")
        frac_str = m.group("frac")
        digits_only = whole_str.replace(",", "")
        # Leave long digit strings (phone/ID/hash-like) or leading-zero codes (007, 04) alone.
        if len(digits_only) > 12 or (len(digits_only) > 1 and digits_only.startswith("0")):
            return m.group(0)
        if frac_str is not None:
            return _decimal_to_spoken_words(whole_str, frac_str, negative=neg)
        prefix = "minus " if neg else ""
        return f"{prefix}{int_to_spoken_words(int(digits_only))}"

    out = _CURRENCY_RE.sub(_repl_currency, text)
    out = _PERCENT_RE.sub(_repl_percent, out)
    out = _TIME_RE.sub(_repl_time, out)
    out = _ORDINAL_RE.sub(_repl_ordinal, out)
    out = _RANGE_RE.sub(_repl_range, out)
    out = _SCALE_NUM_RE.sub(_repl_scale_num, out)
    out = _PLAIN_NUM_RE.sub(_repl_plain_num, out)
    return out


def prepare_text_for_speech(text: str) -> str:
    """Clean Markdown / code / applets and spell out numbers into natural spoken prose."""
    if not text:
        return ""
    cleaned = str(text).replace("\r\n", "\n")
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"```[\s\S]*$", " ", cleaned)
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", " ", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(
        r"^\s*\|(.+?)\|\s*$",
        lambda m: ", ".join(c.strip() for c in m.group(1).split("|") if c.strip()),
        cleaned,
        flags=re.MULTILINE,
    )
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*>\s?", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(\*\*|__|~~|\*)", "", cleaned)
    cleaned = re.sub(r"(?<!\w)_+|_+(?!\w)", "", cleaned)
    cleaned = spell_out_numbers_for_speech(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > MAX_SPEECH_CHARS:
        cut = cleaned[:MAX_SPEECH_CHARS]
        last_stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        cleaned = cut[: last_stop + 1].strip() if last_stop > MAX_SPEECH_CHARS // 2 else cut.strip()
    return cleaned


def normalize_audio_to_wav(raw: bytes) -> bytes:
    """Ensure uploaded audio is a clean PCM16 RIFF/WAVE payload for NeMo-Speech."""
    if not raw or len(raw) < 44:
        raise ValueError("Audio payload is empty or too short.")
    if len(raw) > MAX_AUDIO_BYTES:
        raise ValueError("Audio payload exceeds the 32 MiB limit.")
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return raw
    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError("Unsupported audio format. Send a WAV, FLAC, or OGG audio clip.") from exc
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    out = io.BytesIO()
    sf.write(out, audio, int(sr), format="WAV", subtype="PCM_16")
    return out.getvalue()


def _drain_stream(stream, tail: deque[str]) -> None:
    try:
        for line in iter(stream.readline, b""):
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                tail.append(text)
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _find_magpie_assets(models_dir: Path = DEFAULT_NEMO_MODELS_DIR) -> tuple[Path | None, Path | None, Path | None]:
    """Locate MagpieTTS GGUF, NanoCodec GGUF, and tokenizer directory under NeMoSpeech cache."""
    if not models_dir.is_dir():
        return None, None, None
    magpie_gguf = next(models_dir.rglob("magpie_tts*.gguf"), None)
    codec_gguf = next(models_dir.rglob("*nano_codec*.gguf"), None)
    tok_dir = None
    if magpie_gguf is not None:
        candidate = magpie_gguf.parent / "tokenizer"
        if candidate.is_dir():
            tok_dir = candidate
    return magpie_gguf, codec_gguf, tok_dir


class VoiceManager:
    """Manages lazy-loaded local STT and multi-engine TTS (MagpieTTS, Kokoro-82M, Qwen3-TTS)."""

    def __init__(
        self,
        get_settings: Callable[[], VoiceSettings],
        *,
        nemo_exe: Path = DEFAULT_NEMO_EXE,
        nemo_index: Path = DEFAULT_NEMO_INDEX,
        nemo_models_dir: Path = DEFAULT_NEMO_MODELS_DIR,
        tts_site: Path = DEFAULT_TTS_SITE,
        kokoro_dir: Path = DEFAULT_KOKORO_DIR,
    ) -> None:
        self._get_settings = get_settings
        self.nemo_exe = Path(nemo_exe)
        self.nemo_index = Path(nemo_index)
        self.nemo_models_dir = Path(nemo_models_dir)
        self.tts_site = Path(tts_site)
        self.kokoro_dir = Path(kokoro_dir)
        self._job = _WindowsJob()

        # Shared persistent loopback HTTP client for low-latency local engine calls
        self._http_client: httpx.AsyncClient | None = None

        # STT (Nemotron ASR via nemo-speech.exe)
        self._stt_lock = asyncio.Lock()
        self._stt_proc: subprocess.Popen[bytes] | None = None
        self._stt_port: int | None = None
        self._stt_model_loaded: str | None = None
        self._stt_rc_loaded: int | None = None
        self._stt_state: str = "unloaded"
        self._stt_error: str | None = None
        self._stt_logs: deque[str] = deque(maxlen=40)

        # TTS Engine 1: MagpieTTS (CUDA C++ via nemo-speech.exe)
        self._magpie_lock = asyncio.Lock()
        self._magpie_synth_lock = asyncio.Lock()
        self._magpie_proc: subprocess.Popen[bytes] | None = None
        self._magpie_port: int | None = None
        self._magpie_state: str = "unloaded"
        self._magpie_error: str | None = None
        self._magpie_logs: deque[str] = deque(maxlen=40)

        # TTS Engine 2: Kokoro-82M (ONNX CPU in-process)
        self._kokoro_lock = asyncio.Lock()
        self._kokoro_model: Any = None
        self._kokoro_voices_cache: frozenset[str] | None = None
        self._kokoro_state: str = "unloaded"
        self._kokoro_error: str | None = None

        # TTS Engine 3: Qwen3-TTS (isolated Python worker subprocess)
        self._qwen_lock = asyncio.Lock()
        self._qwen_synth_lock = asyncio.Lock()
        self._qwen_proc: subprocess.Popen[bytes] | None = None
        self._qwen_port: int | None = None
        self._qwen_model_loaded: str | None = None
        self._qwen_state: str = "unloaded"
        self._qwen_error: str | None = None
        self._qwen_logs: deque[str] = deque(maxlen=40)

        # Short-TTL disk probe cache so /api/status never runs recursive rglob() on every poll.
        self._asset_probe_cache: tuple[float, tuple[str, str], dict[str, bool]] | None = None

    def _probe_assets(self, cfg: VoiceSettings, *, force: bool = False) -> dict[str, bool]:
        key = (cfg.stt_model_path, cfg.tts_model_path)
        now = time.monotonic()
        cached = self._asset_probe_cache
        if not force and cached is not None and cached[1] == key and (now - cached[0]) < 10.0:
            return cached[2]
        stt_bin = self.nemo_exe.is_file()
        stt_model = self._stt_model_exists(cfg.stt_model_path)
        qwen_model = self._qwen_model_exists(cfg.tts_model_path)
        qwen_overlay = (self.tts_site / "transformers").is_dir()
        result = {
            "stt_bin": stt_bin,
            "stt_model": stt_model,
            "qwen_model": qwen_model,
            "qwen_overlay": qwen_overlay,
            "qwen_avail": bool(qwen_model and qwen_overlay),
            "kokoro_avail": self._kokoro_available(),
            "magpie_avail": self._magpie_available(),
            "vad_avail": vad_available(),
        }
        self._asset_probe_cache = (now, key, result)
        return result

    def _stt_model_exists(self, path_str: str) -> bool:
        try:
            p = Path(path_str)
            return p.is_file() and p.stat().st_size > 0
        except OSError:
            return False

    def _qwen_model_exists(self, path_str: str) -> bool:
        try:
            p = Path(path_str)
            return all((p / rel).is_file() for rel in TTS_REQUIRED_FILES)
        except OSError:
            return False

    def _kokoro_available(self) -> bool:
        try:
            model_file = self.kokoro_dir / "kokoro-v1.0.onnx"
            voices_file = self.kokoro_dir / "voices-v1.0.bin"
            return model_file.is_file() and voices_file.is_file()
        except OSError:
            return False

    def _magpie_available(self) -> bool:
        if not self.nemo_exe.is_file():
            return False
        magpie_gguf, codec_gguf, tok_dir = _find_magpie_assets(self.nemo_models_dir)
        return bool(magpie_gguf and codec_gguf and tok_dir)

    def _proc_alive(self, proc: subprocess.Popen[bytes] | None) -> bool:
        return proc is not None and proc.poll() is None

    def _resolve_active_tts_engine(
        self,
        requested: str | None = None,
        *,
        avail: dict[str, bool] | None = None,
    ) -> str:
        cfg = self._get_settings()
        cand = requested or cfg.tts_engine
        if avail is None:
            probed = self._probe_assets(cfg)
            avail = {
                "magpie": probed["magpie_avail"],
                "kokoro": probed["kokoro_avail"],
                "qwen3": probed["qwen_avail"],
            }
        if cand in avail and avail[cand]:
            return cand
        for fallback in ("magpie", "kokoro", "qwen3"):
            if avail[fallback]:
                return fallback
        return cand

    def status(self) -> dict[str, Any]:
        cfg = self._get_settings()
        probed = self._probe_assets(cfg)
        stt_bin = probed["stt_bin"]
        stt_model = probed["stt_model"]
        qwen_model = probed["qwen_model"]
        qwen_overlay = probed["qwen_overlay"]
        qwen_avail = probed["qwen_avail"]
        kokoro_avail = probed["kokoro_avail"]
        magpie_avail = probed["magpie_avail"]
        vad_ok = probed["vad_avail"]

        if self._stt_state == "loaded" and not self._proc_alive(self._stt_proc):
            self._stt_state = "unloaded"
            self._stt_port = None
        if self._magpie_state == "loaded" and not self._proc_alive(self._magpie_proc):
            self._magpie_state = "unloaded"
            self._magpie_port = None
        if self._qwen_state == "loaded" and not self._proc_alive(self._qwen_proc):
            self._qwen_state = "unloaded"
            self._qwen_port = None

        engines = {
            "magpie": {
                "available": magpie_avail,
                "state": self._magpie_state,
                "label": "MagpieTTS (CUDA · ~15× RT)",
                "voice": cfg.magpie_voice,
                "voices": list(MAGPIE_VOICES),
                "language": cfg.magpie_language,
                "languages": list(MAGPIE_LANGUAGES),
                "speed": cfg.magpie_speed,
                "error": self._magpie_error,
            },
            "kokoro": {
                "available": kokoro_avail,
                "state": self._kokoro_state,
                "label": "Kokoro-82M (ONNX CPU · 0 VRAM)",
                "voice": cfg.kokoro_voice,
                "voices": list(KOKORO_VOICES),
                "speed": cfg.kokoro_speed,
                "error": self._kokoro_error,
            },
            "qwen3": {
                "available": qwen_avail,
                "state": self._qwen_state,
                "label": "Qwen3-TTS 1.7B (Studio)",
                "voice": cfg.tts_speaker,
                "voices": list(TTS_SPEAKERS),
                "language": cfg.tts_language,
                "languages": list(TTS_LANGUAGES),
                "instruct": cfg.tts_instruct,
                "model_path": cfg.tts_model_path,
                "error": self._qwen_error,
            },
        }
        active_engine = self._resolve_active_tts_engine(
            avail={"magpie": magpie_avail, "kokoro": kokoro_avail, "qwen3": qwen_avail}
        )
        active_info = engines.get(active_engine, engines["qwen3"])

        return {
            "stt": {
                "available": bool(stt_bin and stt_model),
                "state": self._stt_state,
                "binary_exists": stt_bin,
                "model_exists": stt_model,
                "model_path": cfg.stt_model_path,
                "right_context": cfg.stt_right_context,
                "error": self._stt_error,
            },
            "tts": {
                "available": bool(magpie_avail or kokoro_avail or qwen_avail),
                "engine": active_engine,
                "state": active_info["state"],
                "engines": engines,
                "overlay_exists": qwen_overlay,
                "model_exists": qwen_model,
                "model_path": cfg.tts_model_path,
                "speaker": cfg.tts_speaker,
                "language": cfg.tts_language,
                "instruct": cfg.tts_instruct,
                "speakers": list(TTS_SPEAKERS),
                "languages": list(TTS_LANGUAGES),
                "error": active_info["error"],
            },
            "wake": {
                "available": bool(stt_bin and stt_model and vad_ok),
                "vad_available": vad_ok,
                "enabled": cfg.wake_enabled,
                "wake_word": cfg.wake_word,
                "sensitivity": cfg.wake_sensitivity,
            },
            "auto_speak": cfg.auto_speak,
            "dialog_mode": cfg.dialog_mode,
            "thinking_fillers": cfg.thinking_fillers,
            "auto_send_voice": cfg.auto_send_voice,
            "tool_count": len(VOICE_TOOLS),
        }

    def list_voices(self, engine: str | None = None) -> dict[str, Any]:
        """Return structured voice catalog per TTS engine plus currently active selection."""
        st = self.status()
        tts = st["tts"]
        active_engine = tts["engine"]
        engines_map = tts["engines"]
        if engine is not None:
            if engine not in engines_map:
                raise ValueError(f"Unknown TTS engine '{engine}'. Choose from: magpie, kokoro, qwen3.")
            selected_engines = {engine: engines_map[engine]}
        else:
            selected_engines = engines_map
        active_info = engines_map.get(active_engine, {})
        return {
            "active_engine": active_engine,
            "active_voice": active_info.get("voice"),
            "active_speed": active_info.get("speed", 1.0),
            "thinking_fillers": st["thinking_fillers"],
            "engines": {
                name: {
                    "available": info["available"],
                    "state": info["state"],
                    "label": info["label"],
                    "active_voice": info["voice"],
                    "voices": list(info["voices"]),
                    **({"speed": info["speed"]} if "speed" in info else {}),
                    **({"language": info["language"], "languages": list(info["languages"])} if "language" in info else {}),
                }
                for name, info in selected_engines.items()
            },
        }

    def resolve_voice_change(
        self,
        *,
        engine: str | None = None,
        voice: str | None = None,
        speed: float | None = None,
        language: str | None = None,
        instruct: str | None = None,
    ) -> dict[str, Any]:
        """Validate and compute an updated VoiceSettings dict for a voice change request."""
        cfg = self._get_settings()
        updated = cfg.model_dump()
        catalog = {
            "magpie": list(MAGPIE_VOICES),
            "kokoro": list(KOKORO_VOICES),
            "qwen3": list(TTS_SPEAKERS),
        }
        # Include all 54 Kokoro voices if Kokoro is already loaded
        if self._kokoro_model is not None:
            try:
                loaded_voices = list(self._kokoro_model.get_voices())
                if loaded_voices:
                    catalog["kokoro"] = sorted(set(catalog["kokoro"]) | set(loaded_voices))
            except Exception:
                pass

        def _match_in(voices_list: list[str], query: str) -> str | None:
            q = query.strip().lower()
            if not q:
                return None
            for v in voices_list:
                if v.lower() == q:
                    return v
            # Partial suffix match for Kokoro e.g. "bella" -> "af_bella", "michael" -> "am_michael"
            for v in voices_list:
                if v.lower().endswith("_" + q):
                    return v
            return None

        target_engine = engine.strip().lower() if isinstance(engine, str) and engine.strip() else None
        if target_engine is not None and target_engine not in catalog:
            raise ValueError(f"Unknown TTS engine '{engine}'. Choose from: magpie, kokoro, qwen3.")

        matched_voice: str | None = None
        if isinstance(voice, str) and voice.strip():
            if target_engine is not None:
                matched_voice = _match_in(catalog[target_engine], voice)
                if matched_voice is None:
                    raise ValueError(
                        f"Voice '{voice}' is not available in engine '{target_engine}'. "
                        f"Available voices: {', '.join(catalog[target_engine])}."
                    )
            else:
                # Prefer current engine first, then check other engines cleanly
                cur = self._resolve_active_tts_engine()
                search_order = [cur] + [e for e in ("magpie", "kokoro", "qwen3") if e != cur]
                for eng in search_order:
                    hit = _match_in(catalog[eng], voice)
                    if hit is not None:
                        target_engine = eng
                        matched_voice = hit
                        break
                if matched_voice is None:
                    summary = "; ".join(f"{k}: {', '.join(v[:8])}" for k, v in catalog.items())
                    raise ValueError(f"Unknown voice '{voice}'. Available voices -> {summary}.")

        if target_engine is None:
            target_engine = self._resolve_active_tts_engine()

        updated["tts_engine"] = target_engine
        if matched_voice is not None:
            if target_engine == "magpie":
                updated["magpie_voice"] = matched_voice
            elif target_engine == "kokoro":
                updated["kokoro_voice"] = matched_voice
            else:
                updated["tts_speaker"] = matched_voice

        if speed is not None:
            val = float(speed)
            if not 0.5 <= val <= 2.0:
                raise ValueError("speed must be between 0.5 and 2.0.")
            if target_engine == "magpie":
                updated["magpie_speed"] = round(val, 2)
            elif target_engine == "kokoro":
                updated["kokoro_speed"] = round(val, 2)

        if isinstance(language, str) and language.strip():
            if target_engine == "magpie":
                if language not in MAGPIE_LANGUAGES:
                    raise ValueError(f"Unsupported MagpieTTS language '{language}'.")
                updated["magpie_language"] = language
            elif target_engine == "qwen3":
                if language not in TTS_LANGUAGES:
                    raise ValueError(f"Unsupported Qwen3-TTS language '{language}'.")
                updated["tts_language"] = language

        if isinstance(instruct, str) and target_engine == "qwen3":
            updated["tts_instruct"] = instruct[:500]

        # Validate through VoiceSettings
        validated = VoiceSettings(**updated)
        active_voice = (
            validated.magpie_voice
            if validated.tts_engine == "magpie"
            else validated.kokoro_voice
            if validated.tts_engine == "kokoro"
            else validated.tts_speaker
        )
        active_speed = (
            validated.magpie_speed
            if validated.tts_engine == "magpie"
            else validated.kokoro_speed
            if validated.tts_engine == "kokoro"
            else 1.0
        )
        return {
            "voice_settings": validated,
            "active_engine": validated.tts_engine,
            "active_voice": active_voice,
            "active_speed": active_speed,
        }

    def _terminate_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass

    async def ensure_stt(self) -> str:
        """Start NeMo-Speech CUDA ASR server on an internal loopback port if not already running."""
        async with self._stt_lock:
            cfg = self._get_settings()
            if (
                self._proc_alive(self._stt_proc)
                and self._stt_port is not None
                and self._stt_state == "loaded"
                and self._stt_model_loaded == cfg.stt_model_path
                and self._stt_rc_loaded == cfg.stt_right_context
            ):
                return f"http://127.0.0.1:{self._stt_port}"

            if not self.nemo_exe.is_file():
                self._stt_state = "error"
                self._stt_error = f"NeMo-Speech executable not found at {self.nemo_exe}."
                raise RuntimeError(self._stt_error)
            if not self._stt_model_exists(cfg.stt_model_path):
                self._stt_state = "error"
                self._stt_error = f"Linked Nemotron ASR model not found at {cfg.stt_model_path}."
                raise RuntimeError(self._stt_error)

            self._terminate_proc(self._stt_proc)
            self._stt_proc = None
            self._stt_port = None
            self._stt_state = "loading"
            self._stt_error = None
            self._stt_logs.clear()

            port = _pick_free_port()
            cmd = [
                str(self.nemo_exe),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--asr-model",
                str(cfg.stt_model_path),
                "--device",
                "cuda:0",
                "--no-ui",
                "--asr.streaming.rnnt_right_context",
                str(cfg.stt_right_context),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.nemo_exe.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._job.add(proc)
            self._stt_proc = proc
            if proc.stdout is not None:
                threading.Thread(target=_drain_stream, args=(proc.stdout, self._stt_logs), daemon=True).start()

            deadline = time.monotonic() + 60.0
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        tail = " | ".join(list(self._stt_logs)[-4:])
                        self._stt_state = "error"
                        self._stt_error = f"NeMo-Speech exited with code {proc.returncode}. {tail}".strip()
                        raise RuntimeError(self._stt_error)
                    try:
                        resp = await client.get(f"http://127.0.0.1:{port}/v1/models")
                        if resp.status_code == 200:
                            self._stt_port = port
                            self._stt_model_loaded = cfg.stt_model_path
                            self._stt_rc_loaded = cfg.stt_right_context
                            self._stt_state = "loaded"
                            return f"http://127.0.0.1:{port}"
                    except Exception:
                        pass
                    await asyncio.sleep(0.06)

            self._terminate_proc(proc)
            self._stt_proc = None
            self._stt_state = "error"
            self._stt_error = "Timed out waiting for NeMo-Speech ASR to become ready."
            raise RuntimeError(self._stt_error)

    async def ensure_magpie(self) -> str:
        """Start native CUDA MagpieTTS server via nemo-speech.exe on an internal loopback port."""
        async with self._magpie_lock:
            if self._proc_alive(self._magpie_proc) and self._magpie_port is not None and self._magpie_state == "loaded":
                return f"http://127.0.0.1:{self._magpie_port}"

            if not self.nemo_exe.is_file():
                self._magpie_state = "error"
                self._magpie_error = f"NeMo-Speech executable not found at {self.nemo_exe}."
                raise RuntimeError(self._magpie_error)
            magpie_gguf, codec_gguf, tok_dir = _find_magpie_assets(self.nemo_models_dir)
            if not (magpie_gguf and codec_gguf and tok_dir):
                self._magpie_state = "error"
                self._magpie_error = "MagpieTTS + NanoCodec model files are not installed."
                raise RuntimeError(self._magpie_error)

            self._terminate_proc(self._magpie_proc)
            self._magpie_proc = None
            self._magpie_port = None
            self._magpie_state = "loading"
            self._magpie_error = None
            self._magpie_logs.clear()

            port = _pick_free_port()
            env = os.environ.copy()
            if self.nemo_index.is_file():
                env["NEMO_SPEECH_MODEL_INDEX"] = str(self.nemo_index)
            cmd = [
                str(self.nemo_exe),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--tts-model",
                str(magpie_gguf),
                "--codec-model",
                str(codec_gguf),
                "--tokenizer-dir",
                str(tok_dir),
                "--device",
                "cuda:0",
                "--tts.preempt",
                "--no-ui",
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.nemo_exe.parent),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._job.add(proc)
            self._magpie_proc = proc
            if proc.stdout is not None:
                threading.Thread(target=_drain_stream, args=(proc.stdout, self._magpie_logs), daemon=True).start()

            deadline = time.monotonic() + 60.0
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        tail = " | ".join(list(self._magpie_logs)[-5:])
                        self._magpie_state = "error"
                        self._magpie_error = f"MagpieTTS exited with code {proc.returncode}. {tail}".strip()
                        raise RuntimeError(self._magpie_error)
                    try:
                        resp = await client.get(f"http://127.0.0.1:{port}/v1/models")
                        if resp.status_code == 200:
                            self._magpie_port = port
                            self._magpie_state = "loaded"
                            return f"http://127.0.0.1:{port}"
                    except Exception:
                        pass
                    await asyncio.sleep(0.06)

            self._terminate_proc(proc)
            self._magpie_proc = None
            self._magpie_state = "error"
            self._magpie_error = "Timed out waiting for MagpieTTS to load."
            raise RuntimeError(self._magpie_error)

    async def ensure_kokoro(self) -> Any:
        """Load Kokoro-82M ONNX in-process on CPU (0 GB VRAM)."""
        async with self._kokoro_lock:
            if self._kokoro_model is not None and self._kokoro_state == "loaded":
                return self._kokoro_model
            if not self._kokoro_available():
                self._kokoro_state = "error"
                self._kokoro_error = f"Kokoro-82M ONNX files not found in {self.kokoro_dir}."
                raise RuntimeError(self._kokoro_error)
            self._kokoro_state = "loading"
            self._kokoro_error = None
            try:
                from kokoro_onnx import Kokoro

                model_path = str(self.kokoro_dir / "kokoro-v1.0.onnx")
                voices_path = str(self.kokoro_dir / "voices-v1.0.bin")
                self._kokoro_model = await asyncio.to_thread(Kokoro, model_path, voices_path)
                self._kokoro_voices_cache = frozenset(self._kokoro_model.get_voices())
                self._kokoro_state = "loaded"
                return self._kokoro_model
            except Exception as exc:
                self._kokoro_model = None
                self._kokoro_state = "error"
                self._kokoro_error = str(exc)
                raise RuntimeError(f"Failed to load Kokoro-82M: {exc}") from exc

    async def ensure_qwen_tts(self) -> str:
        """Start isolated Qwen3-TTS CUDA worker on an internal loopback port if not already running."""
        async with self._qwen_lock:
            cfg = self._get_settings()
            if (
                self._proc_alive(self._qwen_proc)
                and self._qwen_port is not None
                and self._qwen_state == "loaded"
                and self._qwen_model_loaded == cfg.tts_model_path
            ):
                return f"http://127.0.0.1:{self._qwen_port}"

            if not self._qwen_model_exists(cfg.tts_model_path):
                self._qwen_state = "error"
                self._qwen_error = f"Linked Qwen3-TTS model files not found at {cfg.tts_model_path}."
                raise RuntimeError(self._qwen_error)
            if not (self.tts_site / "transformers").is_dir():
                self._qwen_state = "error"
                self._qwen_error = f"TTS transformers overlay missing at {self.tts_site}."
                raise RuntimeError(self._qwen_error)

            self._terminate_proc(self._qwen_proc)
            self._qwen_proc = None
            self._qwen_port = None
            self._qwen_state = "loading"
            self._qwen_error = None
            self._qwen_logs.clear()

            port = _pick_free_port()
            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{self.tts_site}{os.pathsep}{existing_pp}" if existing_pp else str(self.tts_site)
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "inkling_server.tts_worker",
                "--port",
                str(port),
                "--model",
                str(cfg.tts_model_path),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._job.add(proc)
            self._qwen_proc = proc
            if proc.stdout is not None:
                threading.Thread(target=_drain_stream, args=(proc.stdout, self._qwen_logs), daemon=True).start()

            deadline = time.monotonic() + 120.0
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        tail = " | ".join(list(self._qwen_logs)[-5:])
                        self._qwen_state = "error"
                        self._qwen_error = f"Qwen3-TTS worker exited with code {proc.returncode}. {tail}".strip()
                        raise RuntimeError(self._qwen_error)
                    try:
                        resp = await client.get(f"http://127.0.0.1:{port}/health")
                        if resp.status_code == 200 and resp.json().get("loaded"):
                            self._qwen_port = port
                            self._qwen_model_loaded = cfg.tts_model_path
                            self._qwen_state = "loaded"
                            return f"http://127.0.0.1:{port}"
                    except Exception:
                        pass
                    await asyncio.sleep(0.08)

            self._terminate_proc(proc)
            self._qwen_proc = None
            self._qwen_state = "error"
            self._qwen_error = "Timed out waiting for Qwen3-TTS worker to load."
            raise RuntimeError(self._qwen_error)

    async def ensure_tts(self, engine: str | None = None) -> str:
        chosen = self._resolve_active_tts_engine(engine)
        if chosen == "magpie":
            return await self.ensure_magpie()
        if chosen == "kokoro":
            await self.ensure_kokoro()
            return "kokoro://in-process"
        return await self.ensure_qwen_tts()

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(180.0, connect=5.0),
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            )
        return self._http_client

    async def transcribe(self, raw_audio: bytes, *, punctuation: bool = True) -> dict[str, Any]:
        wav_bytes = await asyncio.to_thread(normalize_audio_to_wav, raw_audio)
        base_url = await self.ensure_stt()
        t0 = time.perf_counter()
        data = {}
        if not punctuation:
            data["automatic_punctuation"] = "false"
        client = self._get_http_client()
        resp = await client.post(
            f"{base_url}/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data=data,
            timeout=120.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"STT service returned HTTP {resp.status_code}: {resp.text[:300]}")
        payload = resp.json()
        text = str(payload.get("text") or "").strip()
        return {
            "text": text,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }

    async def _synthesize_magpie(
        self,
        spoken: str,
        *,
        voice: str | None,
        language: str | None,
        speed: float | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        cfg = self._get_settings()
        chosen_voice = voice if voice in MAGPIE_VOICES else cfg.magpie_voice
        chosen_lang = language if language in MAGPIE_LANGUAGES else cfg.magpie_language
        chosen_speed = max(0.5, min(2.0, float(speed if speed is not None else cfg.magpie_speed)))
        base_url = await self.ensure_magpie()
        async with self._magpie_synth_lock:
            t0 = time.perf_counter()
            client = self._get_http_client()
            resp = await client.post(
                f"{base_url}/v1/audio/speech",
                json={
                    "model": "magpie",
                    "input": spoken,
                    "voice": chosen_voice,
                    "language": chosen_lang,
                    "response_format": "wav",
                },
                timeout=60.0,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"MagpieTTS failed ({resp.status_code}): {resp.text[:300]}")
            wav_bytes = resp.content
            elapsed = round(time.perf_counter() - t0, 3)
        duration = ""
        sr = "22050"
        # Fast O(1) RIFF/WAVE header parse avoids spawning libsndfile on every synthesized sentence.
        if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE" and wav_bytes[12:16] == b"fmt ":
            try:
                _audio_fmt, _ch, sr_i, byte_rate = struct.unpack_from("<HHII", wav_bytes, 20)
                if sr_i > 0 and byte_rate > 0:
                    sr = str(sr_i)
                    data_pos = wav_bytes.find(b"data", 36, min(len(wav_bytes), 256))
                    if data_pos != -1 and data_pos + 8 <= len(wav_bytes):
                        data_bytes = struct.unpack_from("<I", wav_bytes, data_pos + 4)[0]
                        duration = str(round(data_bytes / float(byte_rate), 3))
            except Exception:
                pass
        if not duration:
            try:
                info = sf.info(io.BytesIO(wav_bytes))
                duration = str(round(info.duration, 3))
                sr = str(info.samplerate)
            except Exception:
                sr = "22050"
        return wav_bytes, {
            "X-TTS-Engine": "magpie",
            "X-Audio-Duration": duration,
            "X-Sample-Rate": sr,
            "X-Elapsed-Seconds": str(elapsed),
            "X-Playback-Rate": str(round(chosen_speed, 2)),
        }

    async def _synthesize_kokoro(self, spoken: str, *, voice: str | None, speed: float | None) -> tuple[bytes, dict[str, str]]:
        cfg = self._get_settings()
        kokoro = await self.ensure_kokoro()
        available_voices = self._kokoro_voices_cache or frozenset(kokoro.get_voices())
        chosen_voice = voice if (voice and voice in available_voices) else (cfg.kokoro_voice if cfg.kokoro_voice in available_voices else "af_heart")
        chosen_speed = float(speed) if speed is not None else float(cfg.kokoro_speed)
        chosen_speed = max(0.5, min(2.0, chosen_speed))
        lang = "en-gb" if chosen_voice.startswith("b") else "en-us"
        t0 = time.perf_counter()

        def _run():
            samples, sr = kokoro.create(spoken, voice=chosen_voice, speed=chosen_speed, lang=lang)
            buf = io.BytesIO()
            sf.write(buf, samples, int(sr), format="WAV", subtype="PCM_16")
            return buf.getvalue(), len(samples) / float(sr), int(sr)

        wav_bytes, duration, sr = await asyncio.to_thread(_run)
        elapsed = round(time.perf_counter() - t0, 3)
        return wav_bytes, {
            "X-TTS-Engine": "kokoro",
            "X-Audio-Duration": str(round(duration, 3)),
            "X-Sample-Rate": str(sr),
            "X-Elapsed-Seconds": str(elapsed),
        }

    async def _synthesize_qwen(
        self,
        spoken: str,
        *,
        speaker: str | None,
        language: str | None,
        instruct: str | None,
        max_new_tokens: int,
    ) -> tuple[bytes, dict[str, str]]:
        cfg = self._get_settings()
        chosen_speaker = speaker if speaker in TTS_SPEAKERS else cfg.tts_speaker
        chosen_language = language if language in TTS_LANGUAGES else cfg.tts_language
        chosen_instruct = cfg.tts_instruct if instruct is None else instruct
        base_url = await self.ensure_qwen_tts()
        async with self._qwen_synth_lock:
            client = self._get_http_client()
            resp = await client.post(
                f"{base_url}/synthesize",
                json={
                    "text": spoken,
                    "speaker": chosen_speaker,
                    "language": chosen_language,
                    "instruct": chosen_instruct,
                    "max_new_tokens": max_new_tokens,
                },
                timeout=180.0,
            )
        if resp.status_code != 200:
            detail = resp.text[:300]
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise RuntimeError(f"Qwen3-TTS synthesis failed ({resp.status_code}): {detail}")
        meta = {
            "X-TTS-Engine": "qwen3",
            "X-Audio-Duration": resp.headers.get("x-audio-duration", ""),
            "X-Sample-Rate": resp.headers.get("x-sample-rate", "24000"),
            "X-Elapsed-Seconds": resp.headers.get("x-elapsed-seconds", ""),
        }
        return resp.content, meta

    async def synthesize(
        self,
        text: str,
        *,
        engine: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        speed: float | None = None,
        raw_text: bool = False,
        max_new_tokens: int = 1024,
    ) -> tuple[bytes, dict[str, str]]:
        spoken = (text or "").strip() if raw_text else prepare_text_for_speech(text)
        if not spoken:
            raise ValueError("Nothing speakable found in the text.")
        chosen_engine = self._resolve_active_tts_engine(engine)
        if chosen_engine == "magpie":
            return await self._synthesize_magpie(spoken, voice=speaker, language=language, speed=speed)
        if chosen_engine == "kokoro":
            return await self._synthesize_kokoro(spoken, voice=speaker, speed=speed)
        return await self._synthesize_qwen(
            spoken,
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
        )

    async def unload(self, target: str = "all") -> dict[str, Any]:
        if target in ("all", "stt"):
            async with self._stt_lock:
                await asyncio.to_thread(self._terminate_proc, self._stt_proc)
                self._stt_proc = None
                self._stt_port = None
                self._stt_model_loaded = None
                self._stt_rc_loaded = None
                self._stt_state = "unloaded"
                self._stt_error = None
        if target in ("all", "tts", "magpie"):
            async with self._magpie_lock:
                await asyncio.to_thread(self._terminate_proc, self._magpie_proc)
                self._magpie_proc = None
                self._magpie_port = None
                self._magpie_state = "unloaded"
                self._magpie_error = None
        if target in ("all", "tts", "kokoro"):
            async with self._kokoro_lock:
                self._kokoro_model = None
                self._kokoro_state = "unloaded"
                self._kokoro_error = None
                gc.collect()
        if target in ("all", "tts", "qwen3"):
            async with self._qwen_lock:
                await asyncio.to_thread(self._terminate_proc, self._qwen_proc)
                self._qwen_proc = None
                self._qwen_port = None
                self._qwen_model_loaded = None
                self._qwen_state = "unloaded"
                self._qwen_error = None
        return self.status()

    async def shutdown(self) -> None:
        await self.unload("all")
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None
        self._job.close()
