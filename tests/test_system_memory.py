import unittest
from types import SimpleNamespace
from unittest.mock import patch

from inkling_server.system_memory import system_memory


class SystemMemoryTest(unittest.TestCase):
    def test_reports_physical_and_commit_headroom(self):
        gib = 1024 ** 3
        status = SimpleNamespace(physical_available=13 * gib, physical_total=30 * gib,
                                 page_available=105 * gib)
        with patch("inkling_server.system_memory.sys.platform", "win32"), \
             patch("inkling_server.system_memory._read_windows_memory", return_value=status):
            self.assertEqual(system_memory(), {"physical_available_gib": 13.0,
                                               "physical_total_gib": 30.0,
                                               "commit_available_gib": 105.0})

    def test_unavailable_memory_does_not_break_status(self):
        with patch("inkling_server.system_memory.sys.platform", "win32"), \
             patch("inkling_server.system_memory._read_windows_memory", side_effect=OSError):
            self.assertIsNone(system_memory())
        with patch("inkling_server.system_memory.sys.platform", "linux"):
            self.assertIsNone(system_memory())


if __name__ == "__main__":
    unittest.main()
