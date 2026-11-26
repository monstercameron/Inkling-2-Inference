from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .structured import validate_format


MODEL_ROOT = Path.home() / "Desktop" / "LMStudio" / "lmstudio-community" / "Inkling-2-Mini-GGUF"


class LoadSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: str = str(MODEL_ROOT / "Inkling-2-Mini-Q4_K_M.gguf")
    projector_path: str = str(MODEL_ROOT / "mmproj-Inkling-2-Mini-BF16.gguf")
    context_length: int = Field(default=32768, ge=512, le=1048576)
    gpu_memory_fraction: float = Field(default=0.90, gt=0, le=1)


class GenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_tokens: int = Field(default=4096, ge=1, le=131072)
    reasoning_effort: str = Field(default="high", pattern="^(none|minimal|low|medium|high|xhigh|max)$")
    context_compaction: bool = True
    compaction_threshold: float = Field(default=0.80, ge=0.5, le=0.95)
    compaction_keep_turns: int = Field(default=3, ge=1, le=20)
    response_format: str = Field(default="text", pattern="^(text|json_object|json_schema)$")
    json_schema: str = Field(default='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}', max_length=50000)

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


class Settings(BaseModel):
    load: LoadSettings = Field(default_factory=LoadSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
