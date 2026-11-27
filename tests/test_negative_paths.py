"""Negative, boundary, error-path, and security-rejection unit tests for CPU Python modules.

Covers failure & rejection behavior across:
  - inkling_server.weight_map (malformed/non-numeric/negative checkpoint keys)
  - inkling_server.extensions (invalid IDs/schemas, atomic conflict rejection, disabled/unknown tools, broken plugins & hooks)
  - inkling_server.tool_protocol (bad roles, missing IDs, malformed/non-object JSON arguments, undeclared tools)
  - inkling_server.math_engine (empty/syntax/div-by-zero/unsafe AST/unknown equations/bad params/runtime failures)
  - inkling_server.filesystem (missing paths, blank paths, unknown tools)
  - inkling_server.web_search (SSRF IPv6/link-local/CGNAT/unspecified/bad schemes, missing args/API keys)
  - inkling_server.applet_actions (invalid names/kinds/methods/URLs/headers, Python runtime exceptions, missing actions)
  - inkling_server.app FastAPI endpoints (CSRF 403, invalid settings 422, invalid chat payloads, unknown extension tools)
"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server import app as app_mod
from inkling_server.applet_actions import AppletActionStore
from inkling_server.extensions import (
    ExtensionRegistry,
    FeaturePlugin,
    ModelAdapter,
    SkillDefinition,
    ToolGroup,
)
from inkling_server.filesystem import call_fs_tool, fs_find_files, fs_list_dir, fs_read_file
from inkling_server.math_engine import call_math_tool, evaluate_expression, run_safe_python, solve_equation
from inkling_server.settings import SearchSettings
from inkling_server.tool_protocol import normalize_message, openai_tool_calls
from inkling_server.web_search import SearchManager, validate_public_web_url
from inkling_server.weight_map import map_safetensors_key


class TestWeightMapNegative(unittest.TestCase):
    def test_malformed_and_negative_attn_res_keys_return_none(self):
        for bad in (
            "",
            "model.llm.attn_res.attn_queries.",
            "model.llm.attn_res.attn_queries.notanint",
            "model.llm.attn_res.attn_queries.-1",
            "model.llm.attn_res.attn_queries.2.extra",
            "model.llm.attn_res.mlp_queries.",
            "model.llm.attn_res.mlp_queries.bad",
            "model.llm.attn_res.mlp_queries.-3",
            "model.llm.layers.",
            "model.llm.layers.0",
            "model.llm.layers.0.nonexistent.weight",
            "model.visual.backbone.layers.0",
            "model.visual.backbone.layers.0.nonexistent.weight",
        ):
            self.assertIsNone(map_safetensors_key(bad), msg=f"Expected None for {bad!r}")


class TestExtensionRegistryNegative(unittest.TestCase):
    def test_invalid_ids_schemas_skills_models_and_features_rejected(self):
        reg = ExtensionRegistry()

        for bad_id in ("", "   ", "123starts_with_digit", "UPPER", "has space", "bad/slash"):
            with self.assertRaises(ValueError):
                reg.register_tool_group(ToolGroup(id=bad_id, label="Bad", tools=[], handler=lambda n, a: {}))
            with self.assertRaises(ValueError):
                reg.register_feature(FeaturePlugin(id=bad_id, name="Bad"))

        for bad_tool in (
            "not-a-dict",
            {"type": "other", "function": {"name": "ok"}},
            {"type": "function", "function": "not-a-dict"},
            {"type": "function", "function": {"name": ""}},
            {"type": "function", "function": {"name": "bad tool name!"}},
        ):
            with self.assertRaises(ValueError):
                reg.register_tool_group(
                    ToolGroup(id="grp", label="Grp", tools=[bad_tool], handler=lambda n, a: {})  # type: ignore[list-item]
                )

        # Duplicate tool name within the same group is rejected.
        dup = {"type": "function", "function": {"name": "same_name", "description": "dup"}}
        with self.assertRaises(ValueError):
            reg.register_tool_group(ToolGroup(id="dupgrp", label="Dup", tools=[dup, dup], handler=lambda n, a: {}))

        # Invalid skills & models
        with self.assertRaises(ValueError):
            reg.register_skill(SkillDefinition(name="", instructions="hi"))
        with self.assertRaises(ValueError):
            reg.register_skill(SkillDefinition(name="bad name!", instructions="hi"))
        with self.assertRaises(ValueError):
            reg.register_skill(SkillDefinition(name="empty_inst", instructions="   "))
        with self.assertRaises(ValueError):
            reg.register_model(ModelAdapter(id="", label="Empty", loader=lambda *a: None))
        with self.assertRaises(ValueError):
            reg.register_model(ModelAdapter(id="x" * 129, label="TooLong", loader=lambda *a: None))

    def test_failed_group_replacement_is_atomic_and_preserves_existing_tools(self):
        reg = ExtensionRegistry()
        reg.register_tool_group(
            ToolGroup(
                id="group_a",
                label="A",
                tools=[{"type": "function", "function": {"name": "tool_a", "description": "a"}}],
                handler=lambda n, a: {"from": "a"},
            )
        )
        reg.register_tool_group(
            ToolGroup(
                id="group_b",
                label="B",
                tools=[{"type": "function", "function": {"name": "tool_b", "description": "b"}}],
                handler=lambda n, a: {"from": "b"},
            )
        )
        # Attempt to replace group_a with tool_b (owned by group_b) must fail cleanly.
        with self.assertRaises(ValueError):
            reg.register_tool_group(
                ToolGroup(
                    id="group_a",
                    label="A",
                    tools=[{"type": "function", "function": {"name": "tool_b", "description": "conflict"}}],
                    handler=lambda n, a: {"from": "a2"},
                )
            )
        # Original tool_a binding MUST remain intact and callable.
        self.assertIsNotNone(reg.tool_owner("tool_a"))
        self.assertEqual(asyncio.run(reg.call_tool("tool_a", {})), {"from": "a"})

    def test_call_unknown_disabled_and_unregister_missing(self):
        reg = ExtensionRegistry()
        reg.register_tool_group(
            ToolGroup(
                id="disabled_grp",
                label="Disabled",
                tools=[{"type": "function", "function": {"name": "off_tool", "description": "off"}}],
                handler=lambda n, a: {"ok": True},
                enabled=False,
            )
        )
        with self.assertRaises(KeyError):
            asyncio.run(reg.call_tool("nonexistent_tool", {}))
        with self.assertRaises(KeyError):
            asyncio.run(reg.call_tool("off_tool", {}))
        self.assertFalse(reg.unregister_tool_group("missing"))
        self.assertFalse(reg.unregister_skill("missing"))
        self.assertFalse(reg.unregister_model("missing"))

    def test_discover_plugins_isolates_broken_plugins_and_hooks(self):
        reg = ExtensionRegistry()
        self.assertEqual(reg.discover_plugins(Path("/nonexistent/inkling/plugins/dir")), [])

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "broken_syntax.py").write_text("def oops(:\n  pass\n", encoding="utf-8")
            (pdir / "missing_entry.py").write_text("VALUE = 123\n", encoding="utf-8")
            (pdir / "good_one.py").write_text(
                "def register(registry):\n"
                "    @registry.tool(group='good_one', name='good_ping', description='ok')\n"
                "    def good_ping():\n"
                "        return {'ok': True}\n",
                encoding="utf-8",
            )
            loaded = reg.discover_plugins(pdir)
            self.assertEqual(loaded, ["good_one"])
            errs = reg.status()["errors"]
            self.assertIn("broken_syntax", errs)
            self.assertIn("missing_entry", errs)

        # Failing startup/shutdown hooks are isolated and do not crash remaining plugins.
        ran = []
        reg.register_feature(
            FeaturePlugin(
                id="bad_hook",
                name="Bad Hook",
                on_startup=lambda: (_ for _ in ()).throw(RuntimeError("startup boom")),
                on_shutdown=lambda: (_ for _ in ()).throw(RuntimeError("shutdown boom")),
            )
        )
        reg.register_feature(
            FeaturePlugin(
                id="good_hook",
                name="Good Hook",
                on_startup=lambda: ran.append("up"),
                on_shutdown=lambda: ran.append("down"),
            )
        )
        asyncio.run(reg.startup_features())
        asyncio.run(reg.shutdown_features())
        self.assertEqual(ran, ["up", "down"])
        self.assertIn("bad_hook", reg.status()["errors"])


class TestToolProtocolNegative(unittest.TestCase):
    def test_normalize_message_rejects_bad_roles_and_malformed_tool_calls(self):
        with self.assertRaises(ValueError):
            normalize_message({"role": "admin", "content": "hi"})
        with self.assertRaises(ValueError):
            normalize_message({"role": "tool", "content": "missing name and id"})
        with self.assertRaises(ValueError):
            normalize_message({"role": "assistant", "tool_calls": [{"function": {"name": "calc", "arguments": "{bad"}}]})
        with self.assertRaises(ValueError):
            normalize_message({"role": "assistant", "tool_calls": [{"function": {"name": "", "arguments": "{}"}}]})
        with self.assertRaises(ValueError):
            normalize_message({"role": "assistant", "tool_calls": [{"function": {"name": "calc", "arguments": "42"}}]})

    def test_openai_tool_calls_rejects_non_dict_arguments_and_undeclared_names(self):
        tools = [{"type": "function", "function": {"name": "calc"}}]
        with self.assertRaises(ValueError):
            openai_tool_calls({"tool_calls": [{"function": {"name": "calc", "arguments": ["not", "dict"]}}]}, tools)
        with self.assertRaises(ValueError):
            openai_tool_calls({"tool_calls": [{"function": {"name": "evil_tool", "arguments": {}}}]}, tools)


class TestMathEngineNegative(unittest.TestCase):
    def test_calculator_equations_and_python_error_paths(self):
        for bad_expr in ("", "   ", "1 / 0", "2 + * 3", "unknown_var + 1", "(1).__class__"):
            with self.assertRaises((ValueError, ZeroDivisionError), msg=f"Should reject {bad_expr!r}"):
                evaluate_expression(bad_expr)

        with self.assertRaises(ValueError):
            solve_equation("nonexistent_equation", {})
        with self.assertRaises(ValueError):
            solve_equation("pythagorean", {"a": 3})  # missing 'b'
        with self.assertRaises(ValueError):
            solve_equation("bmi", {"weight_kg": 70, "height_m": 0})
        with self.assertRaises(ValueError):
            call_math_tool("math_unknown", {})

        with self.assertRaises(ValueError):
            run_safe_python("result = 1 / 0")


class TestFilesystemNegative(unittest.TestCase):
    def test_missing_and_blank_paths_and_unknown_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "does_not_exist.txt")
            with self.assertRaises(ValueError):
                fs_list_dir("")
            with self.assertRaises(FileNotFoundError):
                fs_list_dir(missing)
            with self.assertRaises(FileNotFoundError):
                fs_read_file(missing)
            with self.assertRaises(FileNotFoundError):
                fs_find_files(missing, pattern="*.py")
            with self.assertRaises(ValueError):
                call_fs_tool("fs_write_file", {"path": missing})


class TestWebSearchNegative(unittest.TestCase):
    def test_ssrf_ipv6_cgnat_metadata_and_bad_schemes_blocked(self):
        for bad_url in (
            "",
            "http://",
            "http://[::1]:8297/api/status",
            "http://0.0.0.0:8297/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/internal",
            "ftp://example.com/file",
            "data:text/html,<h1>x</h1>",
        ):
            with self.assertRaises(ValueError, msg=f"Should block SSRF/bad URL: {bad_url!r}"):
                validate_public_web_url(bad_url)

    def test_search_manager_rejects_bad_tool_missing_args_and_missing_keys(self):
        mgr_ddg = SearchManager(lambda: SearchSettings(provider="duckduckgo"))
        with self.assertRaises(ValueError):
            asyncio.run(mgr_ddg.call_tool("web_unknown", {}))
        with self.assertRaises(ValueError):
            asyncio.run(mgr_ddg.call_tool("web_search", {"query": "   "}))
        with self.assertRaises(ValueError):
            asyncio.run(mgr_ddg.call_tool("web_fetch", {"url": ""}))

        mgr_tavily = SearchManager(lambda: SearchSettings(provider="tavily", tavily_api_key=""))
        with self.assertRaises(ValueError):
            mgr_tavily.search_sync("hello")

        mgr_brave = SearchManager(lambda: SearchSettings(provider="brave", brave_api_key=""))
        with self.assertRaises(ValueError):
            mgr_brave.search_sync("hello")


class TestAppletActionsNegative(unittest.TestCase):
    def test_invalid_registrations_runtime_errors_and_missing_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = AppletActionStore(Path(tmp) / "actions.json")

            for bad_name in ("", "   ", "bad name!", "../escape", "123bad"):
                with self.assertRaises(ValueError):
                    store.register_action(name=bad_name, kind="python", code="result = 1")

            with self.assertRaises(ValueError):
                store.register_action(name="bad_kind", kind="shell", code="echo hi")
            with self.assertRaises(ValueError):
                store.register_action(name="empty_code", kind="python", code="   ")
            with self.assertRaises(ValueError):
                store.register_action(name="bad_url", kind="http", url="file:///etc/passwd", method="GET")
            with self.assertRaises(ValueError):
                store.register_action(name="bad_method", kind="http", url="http://127.0.0.1:9/x", method="TRACE")
            with self.assertRaises(ValueError):
                store.register_action(
                    name="bad_headers",
                    kind="http",
                    url="http://127.0.0.1:9/x",
                    method="POST",
                    headers="not-a-dict",  # type: ignore[arg-type]
                )

            # Runtime exception in Python action returns ok=False without crashing host.
            store.register_action(name="boom", kind="python", code="def run(payload):\n    return 1 / 0\n")
            res = store.run_action("boom", {})
            self.assertFalse(res["ok"])
            self.assertIn("ZeroDivisionError", res["error"])

            with self.assertRaises(KeyError):
                store.run_action("does_not_exist", {})
            with self.assertRaises(KeyError):
                store.delete_action("does_not_exist")


class TestApiNegativeResponses(unittest.TestCase):
    def test_csrf_validation_and_bad_payload_responses(self):
        client = TestClient(app_mod.app)
        self.addCleanup(client.close)

        evil = {"Origin": "https://evil.example"}
        for method, path, payload in (
            ("PUT", "/api/settings", {}),
            ("POST", "/api/memory/call", {"name": "memory_list", "arguments": {}}),
            ("POST", "/api/threads/sync", {"threads": []}),
            ("POST", "/api/extensions/call", {"name": "math_calc", "arguments": {"expression": "1+1"}}),
        ):
            r = client.request(method, path, json=payload, headers=evil)
            self.assertEqual(r.status_code, 403, msg=f"Expected 403 CSRF on {method} {path}, got {r.status_code}")

        # Disallowed HTTP method on /api/settings returns 405.
        self.assertEqual(client.post("/api/settings", json={}).status_code, 405)

        # Unknown extension tool returns 404.
        missing_tool = client.post("/api/extensions/call", json={"name": "no_such_tool", "arguments": {}})
        self.assertEqual(missing_tool.status_code, 404)

        # Invalid settings payload returns 422.
        bad_settings = client.put("/api/settings", json={"generation": {"temperature": 99.0}})
        self.assertEqual(bad_settings.status_code, 422)

        # Invalid /v1/chat/completions payload (empty messages) returns 400 or 422.
        empty_chat = client.post("/v1/chat/completions", json={"messages": [], "stream": False})
        self.assertIn(empty_chat.status_code, (400, 422))

        # Calling /v1/chat/completions while model is unloaded returns 409.
        class _UnloadedService:
            state = "unloaded"
            active_model_id = None
            settings = app_mod.service.settings

        with patch.object(app_mod, "service", _UnloadedService()):
            unloaded = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            self.assertEqual(unloaded.status_code, 409)

        # With a loaded service, >4 stop strings and unsupported roles return 400.
        class _LoadedService:
            state = "loaded"
            active_model_id = "inkling-2-mini"
            settings = app_mod.service.settings

        with patch.object(app_mod, "service", _LoadedService()):
            bad_stop = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "stop": ["a", "b", "c", "d", "e"], "stream": False},
            )
            self.assertEqual(bad_stop.status_code, 400)

            bad_role = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "admin", "content": "hi"}], "stream": False},
            )
            self.assertEqual(bad_role.status_code, 400)


if __name__ == "__main__":
    unittest.main()
