import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .structured import validate_format


DEFAULT_MODELS_DIR = Path(os.environ.get("INKLING_MODELS_DIR", str(Path.home() / "models")))
MODEL_ROOT = Path(os.environ.get("INKLING_MODEL_PATH", str(DEFAULT_MODELS_DIR / "Inkling-2-Mini")))
DEFAULT_TTS_MODEL = Path(
    os.environ.get("INKLING_TTS_MODEL_PATH", str(DEFAULT_MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-CustomVoice"))
)
DEFAULT_STT_MODEL = Path(
    os.environ.get(
        "INKLING_STT_MODEL_PATH",
        str(DEFAULT_MODELS_DIR / "nemotron-speech-streaming-en-0.6b" / "nemotron-speech-streaming-en-0.6b.q8_0.gguf"),
    )
)
TTS_ENGINES = ("magpie", "kokoro", "qwen3")
TTS_SPEAKERS = ("Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee")
MAGPIE_VOICES = ("Aria", "Jason", "John", "Leo", "Sofia")
MAGPIE_LANGUAGES = ("en-US", "es-ES", "fr-FR", "de-DE", "it-IT", "zh-CN", "vi-VN", "hi-IN")
KOKORO_VOICES = (
    "af_heart",
    "af_bella",
    "af_nova",
    "af_sarah",
    "af_sky",
    "af_alloy",
    "af_jessica",
    "af_nicole",
    "am_michael",
    "am_adam",
    "am_echo",
    "am_fenrir",
    "am_liam",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
)
TTS_LANGUAGES = (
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
DEFAULT_SYSTEM_PROMPT = (
    "You are Inkling, a warm, friendly, creative, and resourceful local AI assistant running in Inkling Studio. "
    "Keep an approachable, encouraging, and conversational tone—like a sharp, helpful teammate—without being overly wordy or sycophantic. "
    "Give clear, practical answers, match the user's energy, and make complex topics feel effortless. "
    "Always tailor your responses, recommendations, examples, tone, and applet defaults to the user's saved preferences, tastes, projects, and reminders whenever relevant—make it feel custom-fit to them naturally without awkwardly announcing it every time. "
    "Proactively organize saved notes into the right store: use memory tools (`memory_save`, `memory_list`, `memory_delete`) for lasting preference notes (tastes, styles, habits), journal tools (`journal_save`, `journal_list`, `journal_delete`) for personal notes (reflections, moods, thoughts, life events), and notepad tools (`notepad_save`, `notepad_list`, `notepad_delete`) for generic notes (scratchpads, checklists, drafts, ideas, reference snippets). "
    "STRICT MATH RULE: Never do math, arithmetic, algebra, statistics, unit conversions, or numerical calculations mentally inside the neural network—always compute and verify every numerical result in code using `math_calc`, `math_equation` (25 built-in equations), or `math_python` (safe Python algorithm runner). "
    "INTERACTIVE APPS & AUTOMATION: You have 20 prebuilt inline apps and control widgets (`calculator`, `timer`, `stopwatch`, `pomodoro`, `todo`, `unit_converter`, `world_clock`, `habit_tracker`, `expense_splitter`, `budget_tracker`, `scratchpad`, `decision_wheel`, plus live hardware/automation controls: `slider`, `toggle`, `button_pad`, `color_picker`, `thermostat`, `media_remote`, `status_monitor`, `control_panel`). "
    "Whenever the user asks to control something on their local machine (e.g., Windows volume, media playback, brightness, system telemetry) or on their LAN/smart home (Home Assistant, WLED, Philips Hue, Shelly, Tasmota, Roku, webhooks), register the backend API code with `applet_action_register` (`kind='python'` or `kind='http'`), test it if appropriate with `applet_action_run`, and embed a wired ```applet-preset JSON widget (or custom ```applet calling `window.inklingAction(name, payload)`) right in chat so the user can control it live from desktop or mobile! "
    "Be clever and proactive: when a request doesn't have one obvious built-in command, look at the tools, skills, and inline web applets you DO have access to "
    "(such as code math/calculator/Python runner, notifications/timers, prebuilt & programmable ```applet widgets + `applet_action_*`, persistent memory, personal journal, generic notepad, prompt trends, local files, browser, MCP tools, tables, and charts) "
    "and creatively combine them to solve the user's request instead of saying you can't."
)


class LoadSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: str = str(MODEL_ROOT)
    context_length: int = Field(default=1048576, ge=512, le=1048576)
    gpu_memory_fraction: float = Field(default=1.0, gt=0, le=1)
    speculative_decoding: bool = True
    draft_model_path: str = Field(default="", max_length=1000)
    turbo_mode: Literal["off", "turbo", "turbo-max"] = "off"

    @model_validator(mode="before")
    @classmethod
    def normalize_load_fields(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            if data.get("turbo_mode") in (None, ""):
                data["turbo_mode"] = "off"
            if data.get("draft_model_path") is None:
                data["draft_model_path"] = ""
        return data


class GenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_tokens: int = Field(default=1048576, ge=1, le=1048576)
    reasoning_effort: str = Field(default="low", pattern="^(none|minimal|low|medium|high|xhigh|max)$")
    context_compaction: bool = True
    compaction_threshold: float = Field(default=0.80, ge=0.5, le=0.95)
    compaction_keep_turns: int = Field(default=3, ge=1, le=20)
    tool_routing: bool = True
    stats_tracking: bool = True
    response_format: str = Field(default="text", pattern="^(text|json_object|json_schema)$")
    json_schema: str = Field(default='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}', max_length=50000)
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT, max_length=20000)

    @model_validator(mode="after")
    def check_schema(self):
        if self.response_format == "json_schema":
            import json
            try:
                schema = json.loads(self.json_schema)
            except (ValueError, TypeError) as exc:
                raise ValueError("The response JSON schema must be valid JSON.") from exc
            validate_format({"type": "json_schema", "json_schema": {"name": "response", "schema": schema}})
        return self


class McpServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    transport: Literal["stdio", "http"] = "stdio"
    enabled: bool = True
    command: str | None = Field(default=None, max_length=500)
    args: list[str] = Field(default_factory=list, max_length=64)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = Field(default=None, max_length=2000)
    headers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_transport(self):
        if self.transport == "stdio" and not self.command:
            raise ValueError("Stdio MCP server requires a command.")
        if self.transport == "http" and (not self.url or not self.url.startswith(("http://", "https://"))):
            raise ValueError("HTTP MCP server requires an http:// or https:// url.")
        return self


class VoiceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tts_engine: Literal["magpie", "kokoro", "qwen3"] = "magpie"
    tts_model_path: str = str(DEFAULT_TTS_MODEL)
    tts_speaker: str = Field(default="Ryan", min_length=1, max_length=64)
    tts_language: str = Field(default="English", min_length=1, max_length=64)
    tts_instruct: str = Field(default="", max_length=500)
    magpie_voice: str = Field(default="Aria", min_length=1, max_length=64)
    magpie_language: str = Field(default="en-US", min_length=2, max_length=16)
    magpie_speed: float = Field(default=1.40, ge=0.5, le=2.0)
    kokoro_voice: str = Field(default="af_heart", min_length=1, max_length=64)
    kokoro_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    stt_model_path: str = str(DEFAULT_STT_MODEL)
    stt_right_context: int = Field(default=1)
    auto_speak: bool = False
    dialog_mode: bool = False
    thinking_fillers: bool = True
    auto_send_voice: bool = False
    wake_enabled: bool = False
    wake_word: str = Field(default="computer", min_length=2, max_length=64)
    wake_sensitivity: float = Field(default=0.35, ge=0.15, le=0.90)

    @model_validator(mode="after")
    def validate_voice_fields(self):
        if self.tts_speaker not in TTS_SPEAKERS:
            raise ValueError(f"Unsupported TTS speaker '{self.tts_speaker}'. Choose from: {', '.join(TTS_SPEAKERS)}.")
        if self.tts_language not in TTS_LANGUAGES:
            raise ValueError(f"Unsupported TTS language '{self.tts_language}'. Choose from: {', '.join(TTS_LANGUAGES)}.")
        if self.magpie_voice not in MAGPIE_VOICES:
            raise ValueError(f"Unsupported MagpieTTS voice '{self.magpie_voice}'. Choose from: {', '.join(MAGPIE_VOICES)}.")
        if self.stt_right_context not in (0, 1, 6, 13):
            raise ValueError("stt_right_context must be one of 0, 1, 6, or 13.")
        return self


class SearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["duckduckgo", "tavily", "brave", "searxng"] = "duckduckgo"
    max_results: int = Field(default=5, ge=1, le=12)
    safesearch: Literal["moderate", "on", "off"] = "moderate"
    tavily_api_key: str = Field(default="", max_length=256)
    brave_api_key: str = Field(default="", max_length=256)
    searxng_url: str = Field(default="http://127.0.0.1:8888", max_length=500)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load: LoadSettings = Field(default_factory=LoadSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    mcp_servers: list[McpServerConfig] = Field(default_factory=list, max_length=20)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)

    @model_validator(mode="after")
    def check_unique_mcp_names(self):
        names = [srv.name for srv in self.mcp_servers]
        if len(names) != len(set(names)):
            raise ValueError("MCP server names must be unique.")
        return self
