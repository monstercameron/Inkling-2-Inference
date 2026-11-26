import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import launch


class LauncherTest(unittest.TestCase):
    def test_recognizes_inkling_and_rejects_unrelated_services(self):
        with patch.object(launch, "_get_json", side_effect=[{"state": "loaded"}, {"data": [{"id": "inkling-2-mini"}]}]):
            self.assertTrue(launch.running())
        for models in ({"data": [{"id": "other"}]}, {"data": None}, []):
            with self.subTest(models=models), patch.object(launch, "_get_json", side_effect=[{"state": "loaded"}, models]):
                self.assertFalse(launch.running())

    def test_reuses_server_and_refuses_a_port_conflict(self):
        with patch.object(launch, "running", return_value=True), patch.object(launch.subprocess, "Popen") as spawn:
            self.assertFalse(launch.start_server())
            spawn.assert_not_called()
        with patch.object(launch, "running", return_value=False), patch.object(launch, "port_in_use", return_value=True), patch.object(launch.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                launch.start_server()
            spawn.assert_not_called()

    def test_reports_child_failure_without_waiting_for_timeout(self):
        process = Mock()
        process.poll.return_value = 1
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "logs" / "server.log"
            with patch.object(launch, "LOG_FILE", log), patch.object(launch, "running", return_value=False), patch.object(launch, "port_in_use", return_value=False), patch.object(launch.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "exited during startup"):
                    launch.start_server()

    def test_no_browser_option(self):
        with patch.object(launch, "start_server", return_value=True), patch.object(launch.webbrowser, "open") as open_browser:
            self.assertEqual(launch.main(["--no-browser"]), 0)
            open_browser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
