import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from inkling_server import diagnostics, maintenance


class DiagnosticsTests(unittest.TestCase):
    def test_filters_severity_sort_validation_and_content_exclusion(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"INKLING_LOG_LEVEL":"DEBUG", "INKLING_DIAGNOSTICS_DB": str(Path(folder)/"events.db")}):
            # Exercise the real asynchronous writer in its own process, isolated from other suites.
            program = """
from inkling_server.diagnostics import record, request_id
request_id.set('abc')
for level in ('INFO', 'ERROR', 'DEBUG', 'WARNING'):
    try:
        raise ValueError('sensitive fixture payload')
    except ValueError as exc:
        record(level, 'fixture', 'operation.failed', 'Operation failed.', error=exc)
"""
            subprocess.run([sys.executable, "-c", program], cwd=diagnostics.ROOT, check=True)
            result = maintenance.call("inkling_log_query", {"component":"fixture","request_id":"abc","sort":"level","order":"asc"})
            self.assertEqual([row["level"] for row in result["events"]], list(diagnostics.LEVELS))
            self.assertNotIn("sensitive fixture payload", json.dumps(result))
            self.assertTrue(all(row["error_type"] == "ValueError" and row["frames"] for row in result["events"]))
            with patch.dict(os.environ, {"INKLING_LOG_LEVEL":"WARNING"}):
                subprocess.run([sys.executable, "-c", program.replace("fixture", "threshold")], cwd=diagnostics.ROOT, check=True)
            filtered = maintenance.call("inkling_log_query", {"component":"threshold","sort":"level","order":"asc"})
            self.assertEqual([row["level"] for row in filtered["events"]], ["WARNING","ERROR"])
            for bad in ({"sort":"id; DROP TABLE events"}, {"limit":201}, {"level":"TRACE"}):
                self.assertRaises(ValueError, maintenance.call, "inkling_log_query", bad)
            self.assertRaisesRegex(ValueError, "No active", maintenance.call, "inkling_recover", {"action":"restart"})

    def test_managed_restart_and_failed_model_retry(self):
        root = diagnostics.ROOT
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            shutil.copytree(root/"inkling_server", project/"inkling_server", ignore=shutil.ignore_patterns("__pycache__"))
            with (project/"inkling_server"/"app.py").open("a", encoding="utf-8") as app_file:
                app_file.write('\n@app.get("/_fixture_crash")\nasync def fixture_crash():\n    import os\n    os._exit(17)\n')
            schema = project/"internal"/"diagnostics"/"schema.sql"
            schema.parent.mkdir(parents=True)
            shutil.copyfile(diagnostics.SCHEMA, schema)
            (project/"settings.json").write_text(json.dumps({"load":{"model_path":str(project/"absent-checkpoint")}}))
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            with patch.dict(os.environ, {"INKLING_LOG_LEVEL":"DEBUG", "INKLING_DIAGNOSTICS_DB":str(project/"events.db")}):
                command = [sys.executable, "-m", "inkling_server.managed", "--host", "127.0.0.1", "--port", str(port), "--watch-stdin"]
                with (project/"server.log").open("w+") as output, subprocess.Popen(command, cwd=project, stdin=subprocess.PIPE,
                                                                                     stdout=output, stderr=subprocess.STDOUT) as proc:
                    try:
                        self.wait_ready(port, proc)
                        request_id = uuid.uuid4().hex
                        request = Request(f"http://127.0.0.1:{port}/v1/chat/completions?private=query-text",
                                          data=b'{"messages":"private prompt text"}',
                                          headers={"Content-Type":"application/json", "X-Request-ID":request_id,
                                                   "Authorization":"Bearer private-test-value"})
                        with self.assertRaises(HTTPError) as rejected:
                            build_opener(ProxyHandler({})).open(request, timeout=3)
                        self.assertEqual(rejected.exception.headers["X-Request-ID"], request_id)
                        rejected.exception.close()
                        for action, expected in (("restart","succeeded"), ("restart_and_load","failed")):
                            key = uuid.uuid4().hex
                            params = {"port":port, "action":action, "id":key}
                            first = maintenance.call("inkling_recover", params)
                            self.assertEqual(first["id"], key)
                            self.assertEqual(maintenance.call("inkling_recover", params)["id"], key)
                            end = time.monotonic()+100
                            while time.monotonic()<end:
                                job = maintenance.call("inkling_recovery_status", {"id":key})["recovery"]
                                if job["status"] in ("succeeded","failed"):
                                    break
                                time.sleep(0.2)
                            self.assertEqual(job["status"], expected, job)
                            self.assertNotEqual(job["old_pid"], job["new_pid"])
                            self.assertEqual(maintenance.call("inkling_recover", params)["status"], expected)
                        rejected_events = maintenance.call("inkling_log_query", {"request_id":request_id})["events"]
                        self.assertEqual(len(rejected_events), 1)
                        rejected_row = rejected_events[0]
                        self.assertEqual((rejected_row["status"], rejected_row["level"]), (400,"WARNING"))
                        self.assertEqual(rejected_row["route"], "/v1/chat/completions")
                        self.assertIn("validation failed", rejected_row["message"])
                        self.assertNotIn("private", json.dumps(rejected_row))
                        events = maintenance.call("inkling_log_query", {"level":"ERROR", "recovery_id":key})["events"]
                        self.assertTrue(any(e["event"]=="model.reload_failed" and e["frames"] for e in events))
                        self.assertEqual(self.wait_ready(port, proc), "error")
                        with self.assertRaises(OSError):
                            build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/_fixture_crash", timeout=5)
                        self.assertEqual(self.wait_ready(port, proc), "unloaded")
                        end = time.monotonic()+10
                        while time.monotonic()<end:
                            latest = maintenance.call("inkling_recovery_status", {"port":port})["recoveries"][0]
                            if latest["status"]=="succeeded" and latest["old_pid"]==job["new_pid"]:
                                break
                            time.sleep(0.1)
                        self.assertEqual(latest["status"], "succeeded", latest)
                        self.assertEqual(latest["old_pid"], job["new_pid"])
                        auto = maintenance.call("inkling_log_query", {"recovery_id":latest["id"], "event":"recovery.auto_requested"})
                        self.assertEqual(len(auto["events"]), 1)
                    except AssertionError as exc:
                        output.seek(0)
                        trace = maintenance.call("inkling_log_query", {"limit": 5})
                        raise AssertionError(f"{exc}\n{output.read()[-3000:]}\n{trace}") from exc
                    finally:
                        proc.stdin.close()
                        try:
                            proc.wait(timeout=25)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                            self.fail("Manager did not stop when its owning host closed.")
                        if proc.returncode:
                            output.seek(0)
                            self.fail(output.read()[-4000:])

    def wait_ready(self, port, proc):
        end = time.monotonic()+80
        while time.monotonic()<end and proc.poll() is None:
            try:
                with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/api/status", timeout=2) as res:
                    self.assertRegex(res.headers["X-Request-ID"], r"^[0-9a-f]{32}$")
                    return json.load(res)["state"]
            except (OSError, URLError):
                time.sleep(0.2)
        self.fail("Isolated backend did not answer its status endpoint.")


if __name__ == "__main__":
    unittest.main()

