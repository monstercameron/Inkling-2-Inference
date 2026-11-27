"""Example drop-in Inkling Studio plugin.

Files in `plugins/` whose names start with `_` are ignored on startup.
To activate this example, copy or rename it without the leading underscore
(e.g. `plugins/hello_plugin.py`) and restart Inkling Studio.

Everything registered here is automatically discovered by:
- FastAPI (`/api/extensions/*`, `/api/plugins/<id>/*`, `/v1/models`)
- KnowLine System-1 schema-driven tool routing
- GoWebComponents desktop, web, and mobile clients (zero Go edits required)
"""

from __future__ import annotations

from fastapi import APIRouter

from inkling_server.extensions import ExtensionRegistry, FeaturePlugin, SkillDefinition


def register(registry: ExtensionRegistry) -> FeaturePlugin:
    # 1. Register a plug-and-play tool using @registry.tool (sync or async)
    @registry.tool(
        group="hello_ext",
        name="hello_greet",
        description="Return a friendly greeting from the example Inkling Studio plugin.",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the person to greet."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        label="Hello Example",
    )
    def hello_greet(name: str = "world") -> dict:
        return {"ok": True, "greeting": f"Hello, {name}! Welcome to Inkling Studio."}

    # 2. Register an optional FastAPI router mounted at /api/plugins/hello_ext
    router = APIRouter()

    @router.get("/ping")
    async def ping():
        return {"ok": True, "plugin": "hello_ext"}

    # 3. Bundle skills, routes, status, and lifecycle hooks into a FeaturePlugin
    return FeaturePlugin(
        id="hello_ext",
        name="Hello Example Plugin",
        version="1.0.0",
        description="Minimal template showing tools, skills, and custom FastAPI routes.",
        skills=[
            SkillDefinition(
                name="hello_example_skill",
                group="hello_ext",
                instructions="Use hello_greet when the user explicitly asks to test the example plugin.",
            )
        ],
        router=router,
        status_fn=lambda: {"ready": True},
    )
