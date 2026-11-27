"""Clean, good-path and contract unit tests for core CPU Python modules.

Covers:
  - inkling_server.errors (error_message, ModelLoadCancelled)
  - inkling_server.settings (Pydantic settings schemas & validators)
  - inkling_server.structured (validate_format, validate_output)
  - inkling_server.applets (call_applet_tool + built-in ExtensionRegistry dispatch)
  - inkling_server.notifications (NOTIFY_TOOLS schema sanity)
  - inkling_server.browser (URL/loopback/HTML pure helpers & BROWSER_TOOLS schemas)
  - inkling_server.weight_map (map_safetensors_key across all tensor groups)
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from inkling_server.applet_actions import AppletActionStore
from inkling_server.applets import APPLET_TOOLS, PRESET_IDS, call_applet_tool
from inkling_server.browser import (
    BROWSER_TOOLS,
    _clean_html,
    _is_inkling_server_url,
    _is_loopback_host,
    _normalize_web_url,
)
from inkling_server.errors import ModelLoadCancelled, error_message
from inkling_server.notifications import NOTIFY_TOOLS
from inkling_server.settings import (
    GenerationSettings,
    LoadSettings,
    McpServerConfig,
    SearchSettings,
    Settings,
    VoiceSettings,
)
from inkling_server.structured import validate_format, validate_output
from inkling_server.weight_map import map_safetensors_key


class TestErrors(unittest.TestCase):
    def test_error_message_returns_explicit_message(self):
        self.assertEqual(error_message(ValueError("  bad input  ")), "bad input")

    def test_error_message_empty_timeout_memory_connection_and_generic(self):
        self.assertIn("timed out", error_message(TimeoutError()).lower())
        self.assertIn("out of memory", error_message(MemoryError()).lower())

        class OutOfMemoryError(RuntimeError):
            pass

        self.assertIn("out of memory", error_message(OutOfMemoryError()).lower())
        self.assertIn("connection closed", error_message(ConnectionError()).lower())
        generic = error_message(KeyError())
        self.assertIn("KeyError", generic)

    def test_model_load_cancelled_is_exception(self):
        err = ModelLoadCancelled("cancelled by user")
        self.assertIsInstance(err, Exception)
        self.assertEqual(error_message(err), "cancelled by user")


class TestSettings(unittest.TestCase):
    def test_default_settings_construct_cleanly(self):
        cfg = Settings()
        self.assertEqual(cfg.generation.response_format, "text")
        self.assertEqual(cfg.voice.tts_engine, "magpie")
        self.assertEqual(cfg.voice.magpie_voice, "Aria")
        self.assertEqual(cfg.search.provider, "duckduckgo")
        self.assertEqual(cfg.mcp_servers, [])

    def test_load_settings_bounds_and_extra_forbid(self):
        ok = LoadSettings(context_length=8192, gpu_memory_fraction=0.75)
        self.assertEqual(ok.context_length, 8192)
        with self.assertRaises(ValidationError):
            LoadSettings(context_length=128)
        with self.assertRaises(ValidationError):
            LoadSettings(gpu_memory_fraction=0)
        with self.assertRaises(ValidationError):
            LoadSettings(unknown_key=1)  # type: ignore[call-arg]

    def test_generation_settings_json_schema_validation(self):
        valid_schema = json.dumps({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        })
        cfg = GenerationSettings(response_format="json_schema", json_schema=valid_schema)
        self.assertEqual(cfg.response_format, "json_schema")

        with self.assertRaises(ValidationError):
            GenerationSettings(response_format="json_schema", json_schema="{bad json")
        with self.assertRaises(ValidationError):
            GenerationSettings(response_format="json_schema", json_schema='{"type":"array"}')

    def test_mcp_server_config_transport_requirements(self):
        stdio = McpServerConfig(name="local_tools", transport="stdio", command="python", args=["-m", "demo"])
        self.assertEqual(stdio.command, "python")
        http = McpServerConfig(name="remote_mcp", transport="http", url="https://mcp.example.com/sse")
        self.assertEqual(http.url, "https://mcp.example.com/sse")

        with self.assertRaises(ValidationError):
            McpServerConfig(name="missing_cmd", transport="stdio")
        with self.assertRaises(ValidationError):
            McpServerConfig(name="bad_url", transport="http", url="ftp://example.com")
        with self.assertRaises(ValidationError):
            Settings(mcp_servers=[stdio, McpServerConfig(name="local_tools", transport="stdio", command="echo")])

    def test_voice_and_search_settings_validation(self):
        v = VoiceSettings(tts_engine="kokoro", kokoro_voice="af_nova", stt_right_context=6)
        self.assertEqual(v.stt_right_context, 6)
        with self.assertRaises(ValidationError):
            VoiceSettings(tts_speaker="NotASpeaker")
        with self.assertRaises(ValidationError):
            VoiceSettings(tts_language="Klingon")
        with self.assertRaises(ValidationError):
            VoiceSettings(magpie_voice="UnknownVoice")
        with self.assertRaises(ValidationError):
            VoiceSettings(stt_right_context=4)

        s = SearchSettings(provider="searxng", max_results=8, safesearch="off")
        self.assertEqual(s.max_results, 8)
        with self.assertRaises(ValidationError):
            SearchSettings(max_results=50)


class TestStructured(unittest.TestCase):
    def test_validate_format_good_paths(self):
        self.assertEqual(validate_format({"type": "text"}), {"type": "text"})
        self.assertEqual(
            validate_format({"type": "json_object"}),
            {"type": "json_object", "schema": {"type": "object"}},
        )
        schema = {
            "type": "object",
            "$defs": {"item": {"type": "string"}},
            "properties": {"name": {"$ref": "#/$defs/item"}},
            "required": ["name"],
            "additionalProperties": False,
        }
        res = validate_format({
            "type": "json_schema",
            "json_schema": {"name": "demo_schema", "strict": True, "schema": schema},
        })
        self.assertEqual(res["type"], "json_schema")
        self.assertEqual(res["schema"], schema)

    def test_validate_format_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            validate_format("not a dict")
        with self.assertRaises(ValueError):
            validate_format({"type": "text", "extra": True})
        with self.assertRaises(ValueError):
            validate_format({"type": "json_schema", "json_schema": {"name": "", "schema": {"type": "object"}}})
        with self.assertRaises(ValueError):
            validate_format({
                "type": "json_schema",
                "json_schema": {
                    "name": "bad_ref",
                    "schema": {"type": "object", "properties": {"x": {"$ref": "https://evil.example/s.json"}}},
                },
            })

    def test_validate_output_accepts_valid_and_rejects_non_finite(self):
        schema = {
            "type": "object",
            "properties": {"score": {"type": "number"}},
            "required": ["score"],
            "additionalProperties": False,
        }
        self.assertEqual(validate_output('{"score": 42.5}', schema), {"score": 42.5})
        with self.assertRaises(ValueError):
            validate_output('{"score": NaN}', schema)
        with self.assertRaises(ValueError):
            validate_output('{"score": Infinity}', schema)
        with self.assertRaises(ValueError):
            validate_output('{"score": "wrong"}', schema)


class TestAppletsAndNotify(unittest.TestCase):
    def test_applet_and_notify_tool_schemas(self):
        self.assertGreaterEqual(len(PRESET_IDS), 18)
        for group in (APPLET_TOOLS, NOTIFY_TOOLS):
            names = set()
            for tool in group:
                self.assertEqual(tool["type"], "function")
                fn = tool["function"]
                self.assertTrue(fn["name"])
                self.assertNotIn(fn["name"], names)
                names.add(fn["name"])
                self.assertEqual(fn["parameters"]["type"], "object")
        self.assertEqual(len(NOTIFY_TOOLS), 5)

    def test_call_applet_tool_full_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = AppletActionStore(Path(tmp) / "actions.json")

            listed = call_applet_tool(store, "applet_presets_list", {})
            self.assertTrue(listed["ok"])
            self.assertEqual(listed["count"], len(PRESET_IDS))

            controls = call_applet_tool(store, "applet_presets_list", {"category": "controls"})
            self.assertTrue(controls["ok"])
            self.assertGreater(controls["count"], 0)
            self.assertTrue(all(p["category"] == "controls" for p in controls["presets"]))

            src = call_applet_tool(store, "applet_preset_source", {"preset_id": "slider"})
            self.assertTrue(src["ok"])
            self.assertEqual(src["preset"]["id"], "slider")
            with self.assertRaises(ValueError):
                call_applet_tool(store, "applet_preset_source", {})

            reg = call_applet_tool(
                store,
                "applet_action_register",
                {
                    "name": "double_val",
                    "kind": "python",
                    "description": "Doubles payload.value",
                    "code": "def run(payload):\n    return {'doubled': int(payload.get('value', 0)) * 2}\n",
                },
            )
            self.assertTrue(reg["ok"])
            self.assertEqual(reg["action"]["name"], "double_val")

            actions = call_applet_tool(store, "applet_action_list", {"include_code": True})
            self.assertEqual(actions["count"], 1)
            self.assertIn("def run", actions["actions"][0]["code"])

            run_res = call_applet_tool(store, "applet_action_run", {"name": "double_val", "payload": {"value": 21}})
            self.assertTrue(run_res["ok"])
            self.assertEqual(run_res["doubled"], 42)

            deleted = call_applet_tool(store, "applet_action_delete", {"name": "double_val"})
            self.assertTrue(deleted["deleted"])

            with self.assertRaises(KeyError):
                call_applet_tool(store, "applet_unknown_tool", {})

    def test_builtin_registry_applets_and_math_dispatch(self):
        # Regression guard: verifies app._register_builtin_extensions() wires
        # call_applet_tool(applet_action_store, n, a) with the right argument order.
        import inkling_server.app as app_mod

        applet_res = asyncio.run(app_mod.registry.call_tool("applet_presets_list", {"category": "controls"}))
        self.assertTrue(applet_res["ok"])
        self.assertGreater(applet_res["count"], 0)

        math_res = asyncio.run(app_mod.registry.call_tool("math_calc", {"expression": "6 * 7"}))
        self.assertEqual(math_res["result"], 42)

        notify_res = asyncio.run(app_mod.registry.call_tool("notify_send", {"title": "Hi", "message": "Test"}))
        self.assertTrue(notify_res["client_handled"])


class TestBrowserHelpers(unittest.TestCase):
    def test_loopback_and_server_url_guards(self):
        self.assertTrue(_is_loopback_host("localhost"))
        self.assertTrue(_is_loopback_host("app.localhost"))
        self.assertTrue(_is_loopback_host("127.0.0.1"))
        self.assertTrue(_is_loopback_host("[::1]"))
        self.assertTrue(_is_loopback_host("0.0.0.0"))
        self.assertFalse(_is_loopback_host("example.com"))
        self.assertFalse(_is_loopback_host(""))

        self.assertTrue(_is_inkling_server_url("http://127.0.0.1:8297/api/status", 8297))
        self.assertTrue(_is_inkling_server_url("http://localhost:8297/", 8297))
        self.assertFalse(_is_inkling_server_url("http://127.0.0.1:9000/", 8297))
        self.assertFalse(_is_inkling_server_url("https://example.com:8297/", 8297))
        self.assertFalse(_is_inkling_server_url("http://127.0.0.1:8297/", None))

    def test_normalize_web_url_and_clean_html(self):
        self.assertEqual(_normalize_web_url("example.com/docs"), "https://example.com/docs")
        self.assertEqual(_normalize_web_url("http://example.com"), "http://example.com")
        with self.assertRaises(ValueError):
            _normalize_web_url("   ")
        with self.assertRaises(ValueError):
            _normalize_web_url("file:///etc/passwd")

        cleaned = _clean_html("<div>Hello<!-- secret --><script>alert(1)</script><style>a{}</style>   World</div>")
        self.assertEqual(cleaned, "<div>Hello World</div>")
        self.assertGreaterEqual(len(BROWSER_TOOLS), 8)


class TestWeightMap(unittest.TestCase):
    def test_map_safetensors_key_all_groups(self):
        self.assertEqual(map_safetensors_key("model.llm.embed.weight"), ("text", "model.embed_tokens.weight"))
        self.assertEqual(map_safetensors_key("model.llm.unembed.weight"), ("text", "lm_head.weight"))
        self.assertEqual(
            map_safetensors_key("model.llm.middle_cycle_cross_pass_queries"),
            ("message_query", "model.llm.middle_cycle_cross_pass_queries"),
        )
        # attn_queries index shifts by +1 while mlp_queries stays aligned.
        self.assertEqual(
            map_safetensors_key("model.llm.attn_res.attn_queries.4"),
            ("text", "model.layers.5.attention_input.query"),
        )
        self.assertEqual(
            map_safetensors_key("model.llm.attn_res.mlp_queries.4"),
            ("text", "model.layers.4.mlp_input.query"),
        )
        # Standard layer text weights + controller message gates + experts.
        self.assertEqual(
            map_safetensors_key("model.llm.layers.3.attn.wq_du.weight"),
            ("text", "model.layers.3.self_attn.q_proj.linear.weight"),
        )
        self.assertEqual(
            map_safetensors_key("model.llm.layers.3.controllers.attn.gain_weight"),
            ("text", "model.layers.3.q_message_gate.message_gate_proj.weight"),
        )
        self.assertEqual(
            map_safetensors_key("model.llm.layers.7.mlp.experts.w13_weight_scale"),
            ("expert", "7.w13_weight_scale"),
        )
        # Global and per-layer vision weights.
        self.assertEqual(
            map_safetensors_key("model.visual.proj_out.weight"),
            ("vision", "merger.linear_2.weight"),
        )
        self.assertEqual(
            map_safetensors_key("model.visual.backbone.layers.2.mlp.c_fc.weight"),
            ("vision", "layers.2.mlp.fc1.weight"),
        )
        # Malformed / unknown keys safely return None.
        self.assertIsNone(map_safetensors_key("model.llm.layers.3"))
        self.assertIsNone(map_safetensors_key("model.llm.layers.3.unknown.weight"))
        self.assertIsNone(map_safetensors_key("model.visual.backbone.layers.2"))
        self.assertIsNone(map_safetensors_key("unrelated.tensor.weight"))


if __name__ == "__main__":
    unittest.main()
