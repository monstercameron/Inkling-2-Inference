import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from inkling_server import app as app_mod
from inkling_server.applet_actions import AppletActionStore, win_get_volume
from inkling_server.applets import call_applet_tool


class _EchoHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        parsed = json.loads(body or "{}")
        resp = json.dumps({"received": parsed, "path": self.path}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, format, *args):
        pass


class AppletActionStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store_path = Path(self._tmp.name) / "applet_actions.json"
        self.store = AppletActionStore(self.store_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_python_action_register_run_persist_and_validation(self):
        saved = self.store.register_action(
            name="double_val",
            kind="python",
            description="Doubles incoming slider value",
            code="def run(payload):\n    v = int(payload.get('value', 0))\n    return {'ok': True, 'value': v * 2}\n",
        )
        self.assertEqual(saved["name"], "double_val")

        res = self.store.run_action("double_val", {"value": 21})
        self.assertTrue(res["ok"])
        self.assertEqual(res["value"], 42)
        self.assertEqual(res["action"], "double_val")

        # Persistence across reload
        reloaded = AppletActionStore(self.store_path)
        self.assertEqual(reloaded.count(), 1)
        self.assertEqual(reloaded.run_action("double_val", {"value": 5})["value"], 10)

        # Syntax errors rejected immediately at register time
        with self.assertRaises(ValueError):
            self.store.register_action(name="bad_py", kind="python", code="def run(:\n  pass")

        # Timeout enforcement
        self.store.register_action(
            name="slow_act",
            kind="python",
            code="import time\ndef run(payload):\n    time.sleep(3)\n    return {'ok': True}\n",
            timeout_seconds=0.6,
        )
        timed = self.store.run_action("slow_act", {})
        self.assertFalse(timed["ok"])
        self.assertIn("timed out", timed["error"].lower())

        # Delete
        self.store.delete_action("double_val")
        with self.assertRaises(KeyError):
            self.store.get_action("double_val")

    def test_http_action_template_and_ssrf_metadata_block(self):
        # Cloud metadata SSRF blocked
        with self.assertRaises(ValueError):
            self.store.register_action(
                name="bad_ssrf",
                kind="http",
                url="http://169.254.169.254/latest/meta-data/",
                method="GET",
            )

        # LAN / loopback smart-home REST endpoint works with placeholders
        server = HTTPServer(("127.0.0.1", 0), _EchoHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            self.store.register_action(
                name="wled_light",
                kind="http",
                url=f"http://127.0.0.1:{port}/json/state",
                method="POST",
                body_template={"on": "{on}", "bri": "{brightness}", "hex": "{hex}"},
            )
            res = self.store.run_action("wled_light", {"on": True, "brightness": 180, "hex": "#8ce8c2"})
            self.assertTrue(res["ok"])
            self.assertEqual(res["status_code"], 200)
            self.assertEqual(res["data"]["received"], {"on": True, "bri": 180, "hex": "#8ce8c2"})
        finally:
            server.shutdown()
            server.server_close()

    def test_tool_dispatcher_and_windows_volume_read(self):
        listed = call_applet_tool(self.store, "applet_presets_list", {"category": "controls"})
        self.assertTrue(listed["ok"])
        names = {p["id"] for p in listed["presets"]}
        self.assertTrue({"slider", "toggle", "button_pad", "control_panel"}.issubset(names))

        src = call_applet_tool(self.store, "applet_preset_source", {"preset_id": "slider"})
        self.assertTrue(src["ok"])
        self.assertIn("inklingAction", src["preset"]["html"])

        if sys.platform == "win32":
            vol = win_get_volume()
            self.assertIn("value", vol)
            self.assertGreaterEqual(vol["value"], 0)
            self.assertLessEqual(vol["value"], 100)


class AppletActionsApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_store = app_mod.applet_action_store
        app_mod.applet_action_store = AppletActionStore(Path(self._tmp.name) / "api_actions.json")
        self.client = TestClient(app_mod.app)

    def tearDown(self):
        app_mod.applet_action_store = self._orig_store
        self._tmp.cleanup()

    def test_api_register_run_list_delete_and_csrf(self):
        # Foreign origin rejected
        bad = self.client.post(
            "/api/applets/call",
            json={"name": "applet_action_list", "arguments": {}},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(bad.status_code, 403)

        # Register via /api/applets/call
        reg = self.client.post(
            "/api/applets/call",
            json={
                "name": "applet_action_register",
                "arguments": {
                    "name": "echo_slider",
                    "kind": "python",
                    "description": "Echo slider state",
                    "code": "def run(payload):\n    return {'ok': True, 'value': payload.get('value')}\n",
                },
            },
        )
        self.assertEqual(reg.status_code, 200)
        self.assertTrue(reg.json()["ok"])

        # Run via live applet bridge endpoint /api/applets/actions/{name}/run
        run = self.client.post("/api/applets/actions/echo_slider/run", json={"payload": {"value": 73}})
        self.assertEqual(run.status_code, 200)
        self.assertEqual(run.json()["value"], 73)

        # List & delete
        lst = self.client.get("/api/applets/actions")
        self.assertEqual(lst.status_code, 200)
        self.assertEqual(lst.json()["count"], 1)

        rem = self.client.delete("/api/applets/actions/echo_slider")
        self.assertEqual(rem.status_code, 200)
        self.assertEqual(self.client.get("/api/applets/actions").json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
