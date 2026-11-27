import asyncio
import random
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server import app as app_module
from inkling_server.thinking_cues import (
    CUE_TONE_CRITERIA,
    JEV_THOUGHT_CRITERIA,
    THINKING_CUE_BANK,
    TONE_ORDER,
    ThinkingCueSelector,
    classify_jev_type_heuristic,
)


class _FakeDecisionService:
    def __init__(self, *, loaded: bool = True, answers: dict | None = None, fail: bool = False):
        self._loaded = loaded
        self._answers = answers or {}
        self._fail = fail
        self.calls: list[dict] = []

    def is_loaded(self) -> bool:
        return self._loaded

    async def decide_validated(self, payload: dict):
        self.calls.append(payload)
        if self._fail:
            raise RuntimeError("boom")
        return {"answers": self._answers, "inference_ms": 28.4}


class ThinkingCueTests(unittest.TestCase):
    def test_bank_has_5_unique_variations_per_jev_type(self):
        self.assertEqual(set(THINKING_CUE_BANK.keys()), set(JEV_THOUGHT_CRITERIA.keys()))
        self.assertEqual(set(CUE_TONE_CRITERIA.keys()), set(TONE_ORDER))
        all_lines: set[str] = set()
        for jev_type, variations in THINKING_CUE_BANK.items():
            self.assertEqual(set(variations.keys()), set(TONE_ORDER), f"Missing tones for {jev_type}")
            self.assertGreaterEqual(len(variations), 3)
            self.assertLessEqual(len(variations), 5)
            vals = [v.strip() for v in variations.values()]
            self.assertEqual(len(vals), len(set(vals)), f"Duplicate variation inside {jev_type}")
            for line in vals:
                self.assertTrue(line)
                self.assertNotIn("```", line)
                all_lines.add(line)
        self.assertEqual(len(all_lines), len(JEV_THOUGHT_CRITERIA) * len(TONE_ORDER))

    def test_knowline_selection_uses_jev_type_and_rotates_variations(self):
        fake = _FakeDecisionService(
            loaded=True,
            answers={
                "jev_type": {
                    "choice": "math_calculate",
                    "probabilities": {"math_calculate": 0.91, "question_explain": 0.05},
                },
                "cue_tone": {
                    "choice": "focused",
                    "probabilities": {
                        "focused": 0.50,
                        "warm": 0.25,
                        "calm": 0.15,
                        "brisk": 0.06,
                        "expressive": 0.04,
                    },
                },
            },
        )
        selector = ThinkingCueSelector(history_size=8)
        rng = random.Random(42)

        seen: list[str] = []
        for _ in range(5):
            res = asyncio.run(
                selector.pick(
                    fake,
                    "What is the monthly payment on a $214,205 mortgage at 6.5%?",
                    dialog_mode=True,
                    rng=rng,
                )
            )
            self.assertEqual(res.source, "knowline")
            self.assertEqual(res.jev_type, "math_calculate")
            self.assertEqual(res.variations_count, 5)
            self.assertIn(res.text, THINKING_CUE_BANK["math_calculate"].values())
            self.assertAlmostEqual(res.inference_ms, 28.4)
            seen.append(res.text)

        # Anti-repeat ensures all 5 variations are visited across 5 consecutive calls!
        self.assertEqual(len(set(seen)), 5)
        self.assertEqual(len(fake.calls), 5)
        self.assertIn("jev_type", fake.calls[0]["questions"])
        self.assertIn("cue_tone", fake.calls[0]["questions"])

    def test_fallback_when_knowline_unloaded_or_failing(self):
        selector = ThinkingCueSelector(history_size=8)
        unloaded = _FakeDecisionService(loaded=False)
        res_math = asyncio.run(selector.pick(unloaded, "Calculate 15% of $214,205"))
        self.assertEqual(res_math.source, "fallback")
        self.assertEqual(res_math.jev_type, "math_calculate")
        self.assertEqual(len(unloaded.calls), 0)

        failing = _FakeDecisionService(loaded=True, fail=True)
        res_search = asyncio.run(selector.pick(failing, "Search online for the latest weather in Chicago"))
        self.assertEqual(res_search.source, "fallback")
        self.assertEqual(res_search.jev_type, "web_search")

    def test_heuristic_classification_coverage(self):
        cases = [
            ("Calculate 14 * 27", "math_calculate"),
            ("Look up the latest GPU release news online", "web_search"),
            ("Debug this Python function in my kernel", "code_technical"),
            ("Read the log file in my repo folder", "files_workspace"),
            ("Save this note in my notepad", "notes_memory"),
            ("Set a 10 minute reminder for tea", "schedule_plan"),
            ("Brainstorm five creative story ideas", "creative_brainstorm"),
            ("Build a volume slider control panel widget", "applet_control"),
            ("I'm feeling really stressed and overwhelmed today", "personal_support"),
            ("Hey there!", "casual_direct"),
        ]
        for prompt, expected in cases:
            got_type, _ = classify_jev_type_heuristic(prompt)
            self.assertEqual(got_type, expected, f"prompt={prompt!r}")

    def test_thinking_cue_api_endpoint_and_csrf_guard(self):
        fake = _FakeDecisionService(
            loaded=True,
            answers={
                "jev_type": {"choice": "web_search", "probabilities": {"web_search": 0.88}},
                "cue_tone": {"choice": "brisk", "probabilities": {"brisk": 0.60, "warm": 0.30}},
            },
        )
        local_selector = ThinkingCueSelector()
        with (
            patch("inkling_server.app.decision_service", fake),
            patch("inkling_server.app.thinking_cue_selector", local_selector),
        ):
            client = TestClient(app_module.app)
            resp = client.post(
                "/api/voice/thinking-cue",
                json={"prompt": "Search for the latest benchmarks", "dialog_mode": True},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["ok"])
            self.assertEqual(data["source"], "knowline")
            self.assertEqual(data["jev_type"], "web_search")
            self.assertEqual(data["variations_count"], 5)
            self.assertIn(data["text"], THINKING_CUE_BANK["web_search"].values())

            # Foreign origin blocked by CSRF guard
            csrf = client.post(
                "/api/voice/thinking-cue",
                json={"prompt": "Hello"},
                headers={"origin": "https://evil.example"},
            )
            self.assertEqual(csrf.status_code, 403)


if __name__ == "__main__":
    unittest.main()
