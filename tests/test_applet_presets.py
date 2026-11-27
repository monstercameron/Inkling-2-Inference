import unittest

from inkling_server.applet_presets import APPLET_PRESETS, get_applet_preset, list_applet_presets


class AppletPresetsTest(unittest.TestCase):
    def test_all_presets_self_contained_offline_and_valid(self):
        self.assertGreaterEqual(len(APPLET_PRESETS), 20)
        ids = [p["id"] for p in APPLET_PRESETS]
        self.assertEqual(len(ids), len(set(ids)))
        expected = {
            "timer",
            "stopwatch",
            "pomodoro",
            "todo",
            "calculator",
            "slider",
            "toggle",
            "button_pad",
            "color_picker",
            "thermostat",
            "media_remote",
            "status_monitor",
            "control_panel",
        }
        self.assertTrue(expected.issubset(set(ids)))
        for preset in APPLET_PRESETS:
            with self.subTest(preset=preset["id"]):
                self.assertTrue(preset["name"])
                self.assertTrue(preset["description"])
                html = preset["html"]
                self.assertIn("__INKLING_CONFIG__", html)
                self.assertIn("inklingState", html)
                if preset.get("category") == "controls":
                    self.assertIn("inklingAction", html)
                # Ensure 100% offline with zero external CDN links
                self.assertNotIn("http://", html)
                self.assertNotIn("https://", html)
                fetched = get_applet_preset(preset["id"])
                self.assertEqual(fetched["html"], html)

        meta_only = list_applet_presets(include_html=False)
        self.assertTrue(all("html" not in p for p in meta_only))
        with self.assertRaises(KeyError):
            get_applet_preset("does_not_exist")


if __name__ == "__main__":
    unittest.main()
