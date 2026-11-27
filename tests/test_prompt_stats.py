import asyncio
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.prompt_stats import (
    PromptSample,
    PromptStatsStore,
    PromptStatsTracker,
    STATS_TOOLS,
    extract_prompt_sample,
    parse_knowline_stats,
)


class PromptStatsStoreAndTrackerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "stats.db"
        self.store = PromptStatsStore(self.db_path, raw_retention_days=30, max_raw_events=500)
        self.addCleanup(self.store.close)

    def test_extract_prompt_sample_filters_reminders_and_title_calls(self):
        self.assertIsNone(
            extract_prompt_sample([{"role": "user", "content": "[Scheduled Reminder Fired]\nTitle: Break"}])
        )
        self.assertIsNone(
            extract_prompt_sample(
                [
                    {"role": "system", "content": "Generate a concise 3-5 word conversation title. Output only the title."},
                    {"role": "user", "content": "- Hi"},
                ]
            )
        )
        self.assertIsNone(
            extract_prompt_sample(
                [
                    {"role": "user", "content": "Check my notes"},
                    {"role": "tool", "name": "notepad_list", "content": "{}"},
                ]
            )
        )
        s = extract_prompt_sample([{"role": "user", "content": "How does CUDA graph replay work?"}], tool_top="web_search")
        self.assertIsNotNone(s)
        self.assertTrue(s.has_question)
        self.assertEqual(s.tool_top, "web_search")

    def test_rollups_deltas_hour_of_day_and_scalability(self):
        base = datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)
        # Ingest 400 prompts across 8 days to verify O(1) incremental rollups, pruning, and speed.
        t0 = time.perf_counter()
        for i in range(400):
            day_offset = i // 50
            dt = base + timedelta(days=day_offset, hours=(i % 12))
            sample = PromptSample(
                text=f"Prompt {i}?",
                ts_unix=dt.timestamp(),
                local_date=dt.strftime("%Y-%m-%d"),
                local_hour=dt.hour,
                weekday=dt.strftime("%a"),
                word_count=10 + (i % 5),
                char_count=60,
                has_question=True,
                has_code=(i % 3 == 0),
                tool_top="journal_save" if i % 4 == 0 else None,
            )
            # Curiosity trends upward across days; urgency trends downward.
            metrics = {
                "mood": "positive" if day_offset >= 4 else "stressed",
                "intent": "building_coding" if i % 2 == 0 else "question_learning",
                "valence": 40.0 + day_offset * 7.0,
                "urgency": 75.0 - day_offset * 6.0,
                "curiosity": 35.0 + day_offset * 8.0,
                "energy": 55.0 + day_offset * 3.0,
                "cognitive_load": 50.0,
            }
            self.store.record_event(sample, metrics, source="knowline")
        ingest_ms = (time.perf_counter() - t0) * 1000

        self.assertEqual(self.store.total_count(), 400)
        q0 = time.perf_counter()
        trends = self.store.query_trends(window="30d", granularity="daily", now=base + timedelta(days=8))
        query_ms = (time.perf_counter() - q0) * 1000
        self.assertLess(query_ms, 250.0, f"expected fast rollup query, got {query_ms:.1f}ms (ingest {ingest_ms:.1f}ms)")
        self.assertEqual(trends["summary"]["total_prompts"], 400)
        self.assertEqual(len(trends["series"]), 8)
        self.assertGreater(trends["summary"]["deltas"]["curiosity_delta"], 20.0)
        self.assertLess(trends["summary"]["deltas"]["urgency_delta"], -15.0)
        self.assertEqual(trends["mood_distribution"]["positive"], 200)
        self.assertEqual(trends["mood_distribution"]["stressed"], 200)
        self.assertEqual(len(trends["hour_of_day"]), 12)

        # Weekly and recent granularities
        weekly = self.store.query_trends(window="30d", granularity="weekly", now=base + timedelta(days=8))
        self.assertGreaterEqual(len(weekly["series"]), 2)
        recent = self.store.query_trends(window="30d", granularity="recent", recent_limit=10, now=base + timedelta(days=8))
        self.assertEqual(len(recent["series"]), 10)

    def test_async_tracker_waits_until_llm_is_idle(self):
        busy_flag = {"busy": True}
        scored_while_busy = []

        mock_decision = MagicMock()
        mock_decision.is_loaded.return_value = True

        async def fake_decide(payload):
            scored_while_busy.append(busy_flag["busy"])
            return {
                "answers": {
                    "mood": {"type": "choice", "choice": "calm"},
                    "intent": {"type": "choice", "choice": "question_learning"},
                    "valence": {"type": "score", "score": 3.0},
                    "urgency": {"type": "score", "score": 0.6},
                    "curiosity": {"type": "score", "score": 2.7},
                    "energy": {"type": "score", "score": 2.1},
                    "cognitive_load": {"type": "score", "score": 1.8},
                }
            }

        mock_decision.decide_validated = AsyncMock(side_effect=fake_decide)

        async def run():
            tracker = PromptStatsTracker(
                self.store,
                decision_service_getter=lambda: mock_decision,
                is_llm_busy=lambda: busy_flag["busy"],
                idle_settle_seconds=0.05,
                busy_poll_seconds=0.02,
            )
            tracker.start()
            sample = extract_prompt_sample([{"role": "user", "content": "Why do B-trees beat hash indexes for range scans?"}])
            self.assertTrue(tracker.enqueue(sample))
            await asyncio.sleep(0.08)
            # Still busy -> must NOT have run KnowLine yet!
            self.assertEqual(self.store.total_count(), 0)
            busy_flag["busy"] = False
            await asyncio.wait_for(tracker._queue.join(), timeout=2.0)
            await tracker.stop()

        asyncio.run(run())
        self.assertEqual(scored_while_busy, [False])
        self.assertEqual(self.store.total_count(), 1)
        trends = self.store.query_trends(window="7d", granularity="recent")
        self.assertEqual(trends["series"][0]["top_mood"], "calm")
        self.assertEqual(trends["series"][0]["curiosity"], 90.0)

    def test_rest_and_tool_routes_with_origin_guard(self):
        tracker = PromptStatsTracker(
            self.store,
            decision_service_getter=lambda: None,
            is_llm_busy=lambda: False,
        )
        sample = extract_prompt_sample([{"role": "user", "content": "Let's plan our week calmly."}])
        self.store.record_event(
            sample,
            parse_knowline_stats(
                {
                    "mood": {"choice": "calm"},
                    "intent": {"choice": "planning_organizing"},
                    "valence": {"score": 3.0},
                    "urgency": {"score": 1.0},
                    "curiosity": {"score": 1.5},
                    "energy": {"score": 2.0},
                    "cognitive_load": {"score": 1.0},
                }
            ),
            source="knowline",
        )

        with patch("inkling_server.app.stats_store", self.store), patch("inkling_server.app.stats_tracker", tracker):
            client = TestClient(app)
            self.addCleanup(client.close)

            tools = client.get("/api/stats/tools").json()["tools"]
            self.assertEqual([t["function"]["name"] for t in tools], [t["function"]["name"] for t in STATS_TOOLS])

            evil = {"Origin": "https://evil.example"}
            local = {"Origin": "http://127.0.0.1:8297"}
            self.assertEqual(client.post("/api/stats/call", json={"name": "stats_trends", "arguments": {}}, headers=evil).status_code, 403)
            self.assertEqual(client.delete("/api/stats", headers=evil).status_code, 403)

            res = client.post("/api/stats/call", json={"name": "stats_trends", "arguments": {"window": "7d"}}, headers=local)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["summary"]["total_prompts"], 1)
            self.assertEqual(res.json()["summary"]["dominant_mood"], "calm")

            cleared = client.delete("/api/stats", headers=local)
            self.assertEqual(cleared.status_code, 200)
            self.assertEqual(cleared.json()["cleared"], 1)
            self.assertEqual(self.store.total_count(), 0)


if __name__ == "__main__":
    unittest.main()
