import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import APIRouter
from fastapi.testclient import TestClient

from inkling_server import app as app_module
from inkling_server.extensions import (
    ExtensionRegistry,
    FeaturePlugin,
    ModelAdapter,
    SkillDefinition,
    ToolGroup,
)
from inkling_server.service import StreamEvent


class _FakeModelService:
    def __init__(self):
        from inkling_server.settings import Settings

        self.settings = Settings()
        self.state = "unloaded"
        self.active_model_id = None
        self.engine = None
        self.last_messages = None
        self.loaded_adapter_ids = []

    def status(self):
        return {
            "state": self.state,
            "active_model": self.active_model_id or "inkling-2-mini",
            "settings": self.settings.model_dump(),
        }

    async def load(self, model_id=None):
        self.active_model_id = model_id or "inkling-2-mini"
        self.loaded_adapter_ids.append(self.active_model_id)
        self.state = "loaded"
        return self.status()

    async def stream(self, messages, options):
        self.last_messages = messages
        yield StreamEvent("token", f"reply from {self.active_model_id}")
        yield StreamEvent("done", {"finish_reason": "stop", "usage": {}, "tool_calls": []})


class ExtensionRegistryTests(unittest.TestCase):
    def test_decorator_tools_skills_models_and_collision_guard(self):
        reg = ExtensionRegistry()

        @reg.tool(
            group="demo",
            name="demo_add",
            description="Add two numbers.",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        )
        def demo_add(a: float, b: float):
            return {"sum": a + b}

        @reg.tool(
            group="demo",
            name="demo_async_echo",
            description="Echo text asynchronously.",
        )
        async def demo_async_echo(text: str = ""):
            return {"echo": text}

        # Duplicate tool name in another group is rejected
        with self.assertRaises(ValueError):
            reg.register_tool_group(
                ToolGroup(
                    id="conflict",
                    label="Conflict",
                    tools=[{"type": "function", "function": {"name": "demo_add", "description": "dup"}}],
                    handler=lambda n, a: {},
                )
            )

        res1 = asyncio.run(reg.call_tool("demo_add", {"a": 7, "b": 5}))
        self.assertEqual(res1, {"sum": 12})
        res2 = asyncio.run(reg.call_tool("demo_async_echo", {"text": "plug-and-play"}))
        self.assertEqual(res2, {"echo": "plug-and-play"})

        # Laptop-only filtering
        reg.register_tool_group(
            ToolGroup(
                id="local_only",
                label="Local Only",
                tools=[{"type": "function", "function": {"name": "local_op", "description": "local"}}],
                handler=lambda n, a: {"ok": True},
                laptop_only=True,
            )
        )
        all_names = [t["function"]["name"] for t in reg.list_tools(include_builtin=False, include_laptop_only=True)]
        remote_names = [t["function"]["name"] for t in reg.list_tools(include_builtin=False, include_laptop_only=False)]
        self.assertIn("local_op", all_names)
        self.assertNotIn("local_op", remote_names)

        # Skills mode filtering
        reg.register_skill(SkillDefinition(name="dialog_only", instructions="Speak warmly.", modes=("dialog",)))
        reg.register_skill(SkillDefinition(name="always_on", instructions="Be helpful.", modes=("all",)))
        std_names = [s.name for s in reg.list_skills(dialog_mode=False)]
        dlg_names = [s.name for s in reg.list_skills(dialog_mode=True)]
        self.assertEqual(std_names, ["always_on"])
        self.assertEqual(sorted(dlg_names), ["always_on", "dialog_only"])

        # ModelAdapter default switching
        reg.register_model(ModelAdapter(id="m1", label="M1", loader=lambda *a: None))
        reg.register_model(ModelAdapter(id="m2", label="M2", loader=lambda *a: None, default=True))
        self.assertEqual(reg.default_model_id(), "m2")
        self.assertTrue(reg.has_model("m1"))
        self.assertTrue(reg.has_model("m2"))

    def test_discover_drop_in_plugins_and_lifecycle(self):
        reg = ExtensionRegistry()
        started = []
        stopped = []

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            # Underscore files must be skipped
            (pdir / "_ignored.py").write_text("raise RuntimeError('must not load')", encoding="utf-8")
            (pdir / "sample_plug.py").write_text(
                """
from fastapi import APIRouter
from inkling_server.extensions import FeaturePlugin, SkillDefinition

router = APIRouter()

@router.get("/ping")
def ping():
    return {"pong": True}

def register(registry):
    @registry.tool(group="sample_plug", name="sample_ping", description="Ping sample plugin.")
    def sample_ping():
        return {"ok": True, "from": "sample_plug"}

    return FeaturePlugin(
        id="sample_plug",
        name="Sample Plugin",
        skills=[SkillDefinition(name="sample_skill", group="sample_plug", instructions="Use sample_ping.")],
        router=router,
        status_fn=lambda: {"healthy": True},
    )
""",
                encoding="utf-8",
            )
            loaded = reg.discover_plugins(pdir)
            self.assertEqual(loaded, ["sample_plug"])
            self.assertEqual(reg.status()["errors"], {})
            self.assertEqual(reg.status()["feature_count"], 1)
            res = asyncio.run(reg.call_tool("sample_ping", {}))
            self.assertEqual(res["from"], "sample_plug")

        # Lifecycle hooks
        reg.register_feature(
            FeaturePlugin(
                id="hooked",
                name="Hooked",
                on_startup=lambda: started.append("up"),
                on_shutdown=lambda: stopped.append("down"),
            )
        )
        asyncio.run(reg.startup_features())
        asyncio.run(reg.shutdown_features())
        self.assertEqual(started, ["up"])
        self.assertEqual(stopped, ["down"])

    def test_extension_http_api_skills_models_and_csrf(self):
        local_reg = ExtensionRegistry()
        local_reg.register_model(
            ModelAdapter(id="inkling-2-mini", label="Inkling", loader=lambda *a: None, default=True, source="builtin")
        )
        local_reg.register_model(
            ModelAdapter(id="custom-echo-1b", label="Custom Echo", loader=lambda *a: None, owned_by="plugin")
        )

        @local_reg.tool(group="calc_ext", name="calc_double", description="Double a number.")
        def calc_double(n: int = 0):
            return {"doubled": n * 2}

        fake_svc = _FakeModelService()

        with (
            patch("inkling_server.app.registry", local_reg),
            patch("inkling_server.app.service", fake_svc),
        ):
            client = TestClient(app_module.app)

            # Catalog & tools
            cat = client.get("/api/extensions/catalog")
            self.assertEqual(cat.status_code, 200)
            self.assertEqual(cat.json()["status"]["tool_count"], 1)
            self.assertEqual(cat.json()["status"]["model_count"], 2)

            tools_resp = client.get("/api/extensions/tools")
            self.assertEqual(tools_resp.status_code, 200)
            self.assertEqual([t["function"]["name"] for t in tools_resp.json()["tools"]], ["calc_double"])

            # Call extension tool + CSRF guard
            call_resp = client.post("/api/extensions/call", json={"name": "calc_double", "arguments": {"n": 21}})
            self.assertEqual(call_resp.status_code, 200)
            self.assertEqual(call_resp.json(), {"doubled": 42})

            csrf_call = client.post(
                "/api/extensions/call",
                json={"name": "calc_double", "arguments": {"n": 2}},
                headers={"origin": "https://evil.example"},
            )
            self.assertEqual(csrf_call.status_code, 403)

            # Register a runtime skill & confirm it injects into /v1/chat/completions
            sk_resp = client.post(
                "/api/extensions/skills",
                json={
                    "name": "custom_runtime_skill",
                    "instructions": "Always respond with precision.",
                    "system_prompt": "CUSTOM_PLUGIN_SYSTEM_RULE",
                },
            )
            self.assertEqual(sk_resp.status_code, 200)

            # /v1/models lists both built-in and plugin model adapters
            models_resp = client.get("/v1/models")
            self.assertEqual(models_resp.status_code, 200)
            model_ids = [m["id"] for m in models_resp.json()["data"]]
            self.assertIn("inkling-2-mini", model_ids)
            self.assertIn("custom-echo-1b", model_ids)

            # Load custom model adapter via /api/model/load
            load_resp = client.post("/api/model/load", json={"model": "custom-echo-1b"})
            self.assertEqual(load_resp.status_code, 200)
            self.assertEqual(fake_svc.active_model_id, "custom-echo-1b")

            # Chat completion using the registered custom model + injected runtime skill
            chat_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "custom-echo-1b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
            self.assertEqual(chat_resp.status_code, 200)
            self.assertEqual(chat_resp.json()["model"], "custom-echo-1b")
            sys_blob = "\n".join(str(m.get("content", "")) for m in (fake_svc.last_messages or []) if m.get("role") == "system")
            self.assertIn("custom_runtime_skill", sys_blob)
            self.assertIn("CUSTOM_PLUGIN_SYSTEM_RULE", sys_blob)

            # Delete runtime skill
            del_resp = client.delete("/api/extensions/skills/custom_runtime_skill")
            self.assertEqual(del_resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
