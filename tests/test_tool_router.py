import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.journal import JOURNAL_TOOLS
from inkling_server.memory import MEMORY_TOOLS
from inkling_server.notepad import NOTEPAD_TOOLS
from inkling_server.tool_router import (
    assess_prompt_complexity,
    build_routing_state,
    build_tool_criteria,
    format_routing_guidance,
    route_tools_with_decision,
    select_tools_from_scores,
)


def _sample_tools():
    return [
        *MEMORY_TOOLS,
        *JOURNAL_TOOLS,
        *NOTEPAD_TOOLS,
        {
            "type": "function",
            "function": {
                "name": "mcp_spotify_play",
                "description": "Play a track or playlist on Spotify.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp_spotify_pause",
                "description": "Pause Spotify playback.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


class ToolRouterUnitTests(unittest.TestCase):
    def test_criteria_built_dynamically_including_arbitrary_mcp_tools(self):
        tools = _sample_tools()
        criteria = build_tool_criteria(tools, include_direct=True)
        self.assertIn("none", criteria)
        self.assertIn("journal_save", criteria)
        self.assertIn("notepad_save", criteria)
        self.assertIn("memory_save", criteria)
        self.assertIn("mcp_spotify_play", criteria)
        self.assertIn("Spotify", criteria["mcp_spotify_play"])

    def test_select_direct_answer_prunes_tools_when_confident(self):
        tools = _sample_tools()
        probs = {"none": 0.91, "journal_save": 0.03, "notepad_save": 0.02, "memory_save": 0.01}
        res = select_tools_from_scores(tools, probs, required=False)
        self.assertEqual(res.mode, "direct")
        self.assertEqual(res.selected_tools, [])
        self.assertEqual(res.selected_names, [])

    def test_select_tools_keeps_winner_and_structural_siblings(self):
        tools = _sample_tools()
        probs = {
            "none": 0.04,
            "journal_save": 0.84,
            "journal_list": 0.07,
            "notepad_save": 0.03,
            "memory_save": 0.02,
        }
        res = select_tools_from_scores(tools, probs, required=False)
        self.assertEqual(res.mode, "routed")
        self.assertEqual(res.top_tool, "journal_save")
        # Structural prefix expansion keeps journal_* siblings without hard-coding names.
        self.assertIn("journal_save", res.selected_names)
        self.assertIn("journal_list", res.selected_names)
        self.assertIn("journal_delete", res.selected_names)
        self.assertNotIn("mcp_spotify_play", res.selected_names)

    def test_routing_state_tracks_active_turn_tool_prefix(self):
        msgs = [
            {"role": "system", "content": "Huge system prompt"},
            {"role": "user", "content": "Check my grocery list and add eggs"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "notepad_list", "arguments": "{}"}}],
            },
            {"role": "tool", "name": "notepad_list", "tool_call_id": "c1", "content": '{"notes":[{"key":"grocery_list"}]}'},
        ]
        state, active_prefixes = build_routing_state(msgs)
        self.assertNotIn("Huge system prompt", state)
        self.assertIn("User: Check my grocery list", state)
        self.assertIn("Tool result (notepad_list)", state)
        self.assertEqual(active_prefixes, {"notepad_"})

    def test_fallback_when_decision_service_errors(self):
        tools = _sample_tools()
        broken = SimpleNamespace(decide=AsyncMock(side_effect=RuntimeError("CUDA OOM")))
        res = asyncio.run(route_tools_with_decision(broken, [{"role": "user", "content": "Hi"}], tools))
        self.assertEqual(res.mode, "fallback")
        self.assertEqual(len(res.selected_tools), len(tools))

    def test_compound_prompt_expands_multiple_families(self):
        tools = _sample_tools()
        probs = {
            "none": 0.02,
            "notepad_save": 0.60,
            "journal_save": 0.28,
            "memory_save": 0.04,
            "mcp_spotify_play": 0.02,
        }
        res = select_tools_from_scores(tools, probs, required=False)
        self.assertEqual(res.mode, "compound")
        self.assertIn("notepad_save", res.selected_names)
        self.assertIn("journal_save", res.selected_names)
        self.assertNotIn("mcp_spotify_play", res.selected_names)
        guidance = format_routing_guidance(res)
        self.assertIsNotNone(guidance)
        self.assertIn("Multi-part request", guidance)

    def test_open_shared_browser_context_preserves_full_browser_toolset(self):
        from inkling_server.browser import BROWSER_TOOLS

        msgs = [
            {
                "role": "system",
                "content": 'You share a live, interactive web browser panel with the user via browser_* tools. The shared browser currently has "Example Domain" (https://example.com) open.',
            },
            {"role": "user", "content": "Click the Learn more link on this page"},
        ]
        state, active_prefixes = build_routing_state(msgs)
        self.assertIn("browser_", active_prefixes)
        self.assertIn("Example Domain", state)

        tools = [*_sample_tools(), *BROWSER_TOOLS]
        # Even if KnowLine leans toward direct, active open browser context keeps all browser_* tools available.
        probs = {"none": 0.93, "browser_click": 0.03, "browser_dom": 0.02}
        res = select_tools_from_scores(tools, probs, required=False, active_prefixes=active_prefixes)
        self.assertNotEqual(res.mode, "direct")
        browser_names = [t["function"]["name"] for t in BROWSER_TOOLS]
        for bname in browser_names:
            self.assertIn(bname, res.selected_names)

    def test_routed_mode_emits_no_biased_top_match_steering(self):
        tools = _sample_tools()
        probs = {"none": 0.03, "journal_save": 0.88, "journal_list": 0.05, "notepad_save": 0.02}
        res = select_tools_from_scores(tools, probs, required=False)
        self.assertEqual(res.mode, "routed")
        self.assertIsNone(format_routing_guidance(res))

    def test_complex_scope_or_structural_complexity_passes_full_toolset_with_no_steering(self):
        tools = _sample_tools()
        # Even if tool_route softmax put 0.90 on one tool, complex_multi scope keeps all tools.
        probs = {"none": 0.02, "journal_save": 0.90, "notepad_save": 0.04, "mcp_spotify_play": 0.02}
        res = select_tools_from_scores(
            tools,
            probs,
            scope_probs={"complex_multi": 0.55, "single_tool": 0.35, "simple_direct": 0.05, "unclear_vague": 0.05},
        )
        self.assertEqual(res.mode, "passthrough_complex")
        self.assertEqual(len(res.selected_tools), len(tools))
        self.assertIsNone(format_routing_guidance(res))

        # Structural complexity fast gate skips pruning completely on multi-step requests.
        complex_prompt = (
            "1. Calculate my mortgage payment for $450k at 6.5%\n"
            "2. Save the breakdown to my notepad\n"
            "3. Set a reminder to call the lender in 1 hour"
        )
        cinfo = assess_prompt_complexity([{"role": "user", "content": complex_prompt}])
        self.assertTrue(cinfo["is_complex"])
        never_called = SimpleNamespace(decide=AsyncMock(side_effect=AssertionError("should fast-pass")))
        routed = asyncio.run(
            route_tools_with_decision(never_called, [{"role": "user", "content": complex_prompt}], tools)
        )
        self.assertEqual(routed.mode, "passthrough_complex")
        self.assertEqual(len(routed.selected_tools), len(tools))
        self.assertIsNone(format_routing_guidance(routed))

    def test_ambiguous_close_tie_widens_candidates_and_adds_clarification_guidance(self):
        tools = _sample_tools()
        # "save this" split evenly across journal, notepad, and memory (short prompt)
        probs = {
            "none": 0.14,
            "journal_save": 0.30,
            "notepad_save": 0.29,
            "memory_save": 0.25,
            "mcp_spotify_play": 0.02,
        }
        res = select_tools_from_scores(tools, probs, required=False, word_count=4)
        self.assertEqual(res.mode, "ambiguous")
        self.assertIn("journal_save", res.selected_names)
        self.assertIn("notepad_save", res.selected_names)
        self.assertIn("memory_save", res.selected_names)
        guidance = format_routing_guidance(res)
        self.assertIsNotNone(guidance)
        self.assertIn("clarifying question", guidance)

    def test_long_detailed_prompt_with_high_entropy_passes_through_instead_of_false_ambiguity(self):
        tools = _sample_tools()
        probs = {
            "none": 0.42,
            "notepad_save": 0.22,
            "journal_save": 0.18,
            "memory_save": 0.14,
            "mcp_spotify_play": 0.04,
        }
        res = select_tools_from_scores(tools, probs, required=False, word_count=26)
        self.assertEqual(res.mode, "passthrough_complex")
        self.assertEqual(len(res.selected_tools), len(tools))
        self.assertIsNone(format_routing_guidance(res))

    def test_extreme_entropy_falls_back_to_full_toolset(self):
        tools = _sample_tools()
        uniform = {t["function"]["name"]: 1.0 / len(tools) for t in tools}
        res = select_tools_from_scores(tools, uniform, required=False, word_count=3)
        self.assertEqual(res.mode, "ambiguous")
        self.assertEqual(len(res.selected_tools), len(tools))


class ToolRouterChatIntegrationTests(unittest.TestCase):
    def test_chat_completions_routes_tools_when_decision_loaded(self):
        tools = _sample_tools()
        captured_options: dict = {}

        async def fake_complete(messages, options):
            captured_options.update(options)
            return ["Saved to your personal journal."], [], {"finish_reason": "stop", "usage": {}, "metrics": {"tokens_per_second": 42.0}}

        mock_decision = MagicMock()
        mock_decision.is_loaded.return_value = True
        mock_decision.decide_validated = AsyncMock(
            return_value={
                "answers": {
                    "tool_route": {
                        "type": "choice",
                        "choice": "journal_save",
                        "probabilities": {
                            "none": 0.02,
                            "journal_save": 0.89,
                            "journal_list": 0.05,
                            "notepad_save": 0.02,
                            "memory_save": 0.02,
                        },
                    }
                },
                "inference_ms": 48.5,
            }
        )
        mock_decision.unload = AsyncMock()

        with (
            patch("inkling_server.app.decision_service", mock_decision),
            patch("inkling_server.app.service") as mock_service,
        ):
            from inkling_server.settings import Settings

            mock_service.state = "loaded"
            mock_service.engine = object()
            mock_service.settings = Settings()
            mock_service.complete = AsyncMock(side_effect=fake_complete)
            mock_service.unload = AsyncMock()

            with TestClient(app) as client:
                res = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "inkling-2-mini",
                        "stream": False,
                        "messages": [{"role": "user", "content": "Add to my journal that I felt grateful after my walk."}],
                        "tools": tools,
                    },
                )
                self.assertEqual(res.status_code, 200)
                body = res.json()
                routed_names = [t["function"]["name"] for t in captured_options["tools"]]
                self.assertIn("journal_save", routed_names)
                self.assertNotIn("mcp_spotify_play", routed_names)
                self.assertEqual(body["metrics"]["tool_route"]["mode"], "routed")
                self.assertEqual(body["metrics"]["tool_route"]["top_tool"], "journal_save")

    def test_chat_completions_warms_background_and_falls_back_when_unloaded(self):
        tools = _sample_tools()
        captured_options: dict = {}

        async def fake_complete(messages, options):
            captured_options.update(options)
            return ["OK"], [], {"finish_reason": "stop", "usage": {}}

        mock_decision = MagicMock()
        mock_decision.is_loaded.return_value = False
        mock_decision.start_background_warm.return_value = True
        mock_decision.unload = AsyncMock()

        with (
            patch("inkling_server.app.decision_service", mock_decision),
            patch("inkling_server.app.service") as mock_service,
        ):
            from inkling_server.settings import Settings

            mock_service.state = "loaded"
            mock_service.engine = object()
            mock_service.settings = Settings()
            mock_service.complete = AsyncMock(side_effect=fake_complete)
            mock_service.unload = AsyncMock()

            with TestClient(app) as client:
                res = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "inkling-2-mini",
                        "stream": False,
                        "messages": [{"role": "user", "content": "Save my grocery list"}],
                        "tools": tools,
                    },
                )
                self.assertEqual(res.status_code, 200)
                mock_decision.start_background_warm.assert_called_once()
                self.assertEqual(len(captured_options["tools"]), len(tools))


if __name__ == "__main__":
    unittest.main()
