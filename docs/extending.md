# Extending Inkling Studio

Inkling Studio ships a universal, plug-and-play extension API in [`inkling_server/extensions.py`](../inkling_server/extensions.py) so you can add **tools**, **skills**, **model adapters**, and full **feature plugins** in one place—with zero edits to core routing, FastAPI boilerplate, or the GoWebComponents frontend.

## Automatic Wiring

Once registered with `registry`, extensions flow across the entire stack automatically:

- **GoWebComponents Desktop, Web & Mobile UI** (`frontend/chat_service.go`) discovers extension tools from `GET /api/extensions/tools` and dispatches calls through `POST /api/extensions/call`.
- **KnowLine System-1 Tool Router** (`inkling_server/tool_router.py`) scores new tools directly from their OpenAI JSON schemas—no static allowlists.
- **OpenAI `/v1` API** exposes registered models on `GET /v1/models` and merges registered skills into `POST /v1/chat/completions`.
- **Drop-in Discovery**: Any `*.py` file (or package folder with `__init__.py`) placed in `<repo>/plugins/` whose name does not start with `_` is loaded automatically on startup.

See [`plugins/_example_plugin.py`](../plugins/_example_plugin.py) for a copy-paste template.

---

## 1. Add a New Tool (5 Lines)

Use `@registry.tool(...)` for single functions (sync or async), or `registry.register_tool_group(ToolGroup(...))` for multi-tool packages:

```python
from inkling_server.extensions import ExtensionRegistry

def register(registry: ExtensionRegistry):
    @registry.tool(
        group="weather",
        name="weather_forecast",
        description="Get the current weather forecast for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        parallel_safe=True,
        laptop_only=False,
    )
    async def weather_forecast(city: str) -> dict:
        return {"ok": True, "city": city, "summary": "72F and clear"}
```

- Set `laptop_only=True` to hide a tool from remote phone clients (`GET /api/extensions/tools?remote=true`).
- Tools are immediately callable via `POST /api/extensions/call` (`{"name": "weather_forecast", "arguments": {"city": "Austin"}}`) or `POST /api/extensions/groups/weather/call`.

---

## 2. Add a New Skill (Plugin or Live REST)

Register skills in Python:

```python
from inkling_server.extensions import SkillDefinition

registry.register_skill(
    SkillDefinition(
        name="weather_assistant",
        group="weather",
        instructions="Always call weather_forecast before answering local weather questions.",
        system_prompt=None,          # Optional extra system-level rule
        modes=("all",),              # "all" | "dialog" | "standard"
    )
)
```

Or hot-register a skill at runtime over HTTP (no restart required):

```powershell
$body = @{
  name = "concise_reviewer"
  instructions = "Review code changes focusing on correctness, security, and performance."
  modes = @("standard")
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8298/api/extensions/skills `
  -ContentType "application/json" -Body $body
```

Remove a runtime skill with `DELETE /api/extensions/skills/{name}`.

---

## 3. Add a New Model / Inference Engine

Implement an engine object exposing `load(cancel)`, `unload()`, `update_settings(load_settings)`, `generate(messages, options, emit, cancel, emit_reasoning=...)`, `memory_stats()`, and `last_metrics`, then register a `ModelAdapter`:

```python
from inkling_server.extensions import ModelAdapter

def load_my_model(load_settings, cancel, progress=None):
    engine = MyCustomEngine(load_settings)
    engine.load(cancel)
    return engine

def register(registry):
    registry.register_model(
        ModelAdapter(
            id="my-custom-model",
            label="My Custom Model (8B)",
            loader=load_my_model,
            owned_by="local",
            capabilities={"vision": False, "reasoning": True, "tools": True, "streaming": True},
        )
    )
```

Load it via `POST /api/model/load` with `{"model": "my-custom-model"}` and query it through standard `POST /v1/chat/completions` with `"model": "my-custom-model"`.

---

## 4. Bundle a Full Feature Plugin

Combine tools, skills, models, custom FastAPI routes (mounted at `/api/plugins/<id>`), startup/shutdown hooks, and live status reporting into one `FeaturePlugin`:

```python
from fastapi import APIRouter
from inkling_server.extensions import FeaturePlugin, SkillDefinition, ToolGroup

router = APIRouter()

@router.get("/health")
async def health():
    return {"ok": True}

PLUGIN = FeaturePlugin(
    id="my_feature",
    name="My Feature",
    version="1.0.0",
    description="Adds custom tools, skills, and HTTP routes.",
    tool_groups=[...],
    skills=[SkillDefinition(name="my_skill", instructions="...")],
    models=[],
    router=router,
    on_startup=lambda: None,
    on_shutdown=lambda: None,
    status_fn=lambda: {"active": True},
)
```

Inspect everything loaded in the running server at any time via `GET /api/extensions/catalog`.
