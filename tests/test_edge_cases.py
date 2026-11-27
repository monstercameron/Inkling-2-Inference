"""Edge-case & boundary unit tests for core CPU Python modules.

Covers subtle boundaries, Unicode, idempotency, concurrency, tie-breaking, and
fallback exhaustion across:
  - inkling_server.voice (number/currency/time/ordinal/range speech spelling & markdown stripping)
  - inkling_server.threads (tombstone resurrection, LWW tie-breaking, idempotent rev, Unicode, concurrency)
  - inkling_server.thinking_cues (exhausted anti-repeat pool, long prompts, KnowLine malformed/error fallback)
  - inkling_server.memory / journal / notepad (corrupt JSON recovery, tag/category limits, append-on-new, Unicode)
"""

from __future__ import annotations

import asyncio
import random
import tempfile
import threading
import unittest
from pathlib import Path

from inkling_server.journal import JournalStore
from inkling_server.memory import MAX_SUMMARY_CHARS, MemoryStore
from inkling_server.notepad import NotepadStore
from inkling_server.thinking_cues import THINKING_CUE_BANK, ThinkingCueSelector, classify_jev_type_heuristic
from inkling_server.threads import MAX_TITLE_LEN, ThreadStore
from inkling_server.voice import int_to_spoken_words, prepare_text_for_speech, spell_out_numbers_for_speech


class TestVoiceSpeechEdgeCases(unittest.TestCase):
    def test_int_to_spoken_words_boundaries(self):
        self.assertEqual(int_to_spoken_words(0), "zero")
        self.assertEqual(int_to_spoken_words(-42), "minus forty-two")
        self.assertEqual(int_to_spoken_words(100), "one hundred")
        self.assertEqual(int_to_spoken_words(105), "one hundred and five")
        self.assertEqual(int_to_spoken_words(1005), "one thousand and five")
        self.assertEqual(int_to_spoken_words(1_000_000), "one million")
        # >= 10**15 falls back to digit-by-digit speech cleanly.
        huge = int_to_spoken_words(10**15)
        self.assertTrue(huge.startswith("one zero zero"))

    def test_spell_out_numbers_currency_time_ordinal_range_and_preserved_codes(self):
        self.assertEqual(spell_out_numbers_for_speech(""), "")
        self.assertEqual(spell_out_numbers_for_speech("no digits here"), "no digits here")

        # Currency edge cases: singular/plural, 1-digit cent, sub-cent decimal, negative scale, multi-currency.
        self.assertEqual(spell_out_numbers_for_speech("$0.00"), "zero dollars")
        self.assertEqual(spell_out_numbers_for_speech("$0.01"), "one cent")
        self.assertEqual(spell_out_numbers_for_speech("$1.00"), "one dollar")
        self.assertEqual(spell_out_numbers_for_speech("$1.5"), "one dollar and fifty cents")
        self.assertEqual(spell_out_numbers_for_speech("-$2.50M"), "minus two point five zero million dollars")
        self.assertEqual(spell_out_numbers_for_speech("$0.005"), "zero point zero zero five dollars")
        self.assertEqual(spell_out_numbers_for_speech("£1.01"), "one pound and one penny")
        self.assertEqual(spell_out_numbers_for_speech("£1.02"), "one pound and two pence")
        self.assertEqual(spell_out_numbers_for_speech("€0.05"), "five cents")
        self.assertEqual(spell_out_numbers_for_speech("¥500"), "five hundred yen")

        # Percentages, times, ordinals (including 0th and irregulars), ranges, and preserved IDs/leading-zeros.
        self.assertEqual(spell_out_numbers_for_speech("-0.5%"), "minus zero point five percent")
        self.assertEqual(spell_out_numbers_for_speech("0:00"), "zero o'clock")
        self.assertEqual(spell_out_numbers_for_speech("9:05 AM"), "nine oh five AM")
        self.assertEqual(spell_out_numbers_for_speech("12:00 PM"), "twelve PM")
        self.assertEqual(spell_out_numbers_for_speech("0th"), "0th")
        self.assertEqual(spell_out_numbers_for_speech("1st 2nd 3rd 11th 12th 13th 20th 21st 100th"),
                         "first second third eleventh twelfth thirteenth twentieth twenty-first one hundredth")
        self.assertEqual(spell_out_numbers_for_speech("10-20"), "ten to twenty")
        self.assertEqual(spell_out_numbers_for_speech("007 and 04 and 1234567890123"), "007 and 04 and 1234567890123")

    def test_prepare_text_for_speech_handles_unclosed_fences_tables_and_empty(self):
        self.assertEqual(prepare_text_for_speech(""), "")
        md = (
            "# Title\n"
            "See [Inkling](https://example.com) and ![chart](img.png).\n"
            "| Metric | Value |\n"
            "|---|---|\n"
            "| Speed | 15x |\n"
            "```python\nprint('closed')\n```\n"
            "```applet\n<div>unclosed streaming fence"
        )
        spoken = prepare_text_for_speech(md)
        self.assertIn("Title", spoken)
        self.assertIn("Inkling", spoken)
        self.assertNotIn("print('closed')", spoken)
        self.assertNotIn("unclosed streaming fence", spoken)
        self.assertNotIn("https://example.com", spoken)


class TestThreadsSyncEdgeCases(unittest.TestCase):
    def test_draft_skip_idempotency_tombstone_resurrection_and_since_rev(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ThreadStore(Path(tmp) / "threads.db")
            try:
                # 1. Empty starter draft (0 messages) is skipped without bumping rev.
                draft_res = store.upsert_thread({"id": "draft_1", "title": "Draft", "messages": []})
                self.assertFalse(draft_res["changed"])
                self.assertEqual(store.current_rev(), 0)

                # 2. First real upsert bumps rev to 1; identical repeat upsert is idempotent (changed=False, rev stays 1).
                base = {
                    "id": "t_edge",
                    "title": "  Café 🚀 " + ("x" * (MAX_TITLE_LEN + 50)),
                    "created_at": 1000,
                    "updated_at": 2000,
                    "messages": [{"id": "m1", "role": "user", "content": "hello"}, "not-a-dict-ignored"],
                }
                first = store.upsert_thread(base)
                self.assertTrue(first["changed"])
                self.assertEqual(first["rev"], 1)
                self.assertEqual(len(first["thread"]["title"]), MAX_TITLE_LEN)
                self.assertEqual(len(first["thread"]["messages"]), 1)

                repeat = store.upsert_thread(base)
                self.assertFalse(repeat["changed"])
                self.assertEqual(repeat["rev"], 1)

                # 3. Poll with since_rev == current_rev returns compact unchanged response.
                poll = store.list_threads(since_rev=1)
                self.assertEqual(poll, {"rev": 1, "changed": False})

                # 4. Stale older updated_at does not overwrite newer thread.
                stale = store.upsert_thread({
                    "id": "t_edge",
                    "title": "Stale",
                    "created_at": 1000,
                    "updated_at": 1500,
                    "messages": [{"id": "m0", "role": "user", "content": "old"}],
                })
                self.assertFalse(stale["changed"])
                self.assertEqual(stale["rev"], 1)

                # 5. Delete creates tombstone; upsert at <= tombstone timestamp does NOT resurrect; strictly newer DOES.
                del_res = store.delete_thread("t_edge", deleted_at_ms=5000)
                self.assertTrue(del_res["changed"])
                self.assertEqual(store.count(), 0)

                no_resurrect = store.upsert_thread({
                    "id": "t_edge",
                    "title": "Same ts as delete",
                    "updated_at": 5000,
                    "messages": [{"id": "m1", "role": "user", "content": "old"}],
                })
                self.assertFalse(no_resurrect["changed"])
                self.assertEqual(store.count(), 0)

                resurrect = store.upsert_thread({
                    "id": "t_edge",
                    "title": "Undo delete",
                    "updated_at": 5001,
                    "messages": [{"id": "m1", "role": "user", "content": "restored"}],
                })
                self.assertTrue(resurrect["changed"])
                self.assertEqual(store.count(), 1)
            finally:
                store.close()

    def test_concurrent_thread_upserts_preserve_all_threads_and_monotonic_rev(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ThreadStore(Path(tmp) / "concurrent.db")
            try:
                errors: list[Exception] = []

                def worker(idx: int):
                    try:
                        store.upsert_thread({
                            "id": f"thr_{idx}",
                            "title": f"Thread {idx}",
                            "updated_at": 1000 + idx,
                            "messages": [{"id": f"m_{idx}", "role": "user", "content": f"msg {idx}"}],
                        })
                    except Exception as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                self.assertEqual(errors, [])
                self.assertEqual(store.count(), 16)
                self.assertEqual(store.current_rev(), 16)
            finally:
                store.close()


class TestThinkingCuesEdgeCases(unittest.TestCase):
    def test_empty_long_multistep_exhausted_anti_repeat_and_broken_knowline(self):
        self.assertEqual(classify_jev_type_heuristic(""), ("casual_direct", "warm"))
        self.assertEqual(classify_jev_type_heuristic("   \n\t "), ("casual_direct", "warm"))

        # Multi-step bulleted prompt triggers complex_multi.
        multi = "- Calculate the mortgage payment for $300,000\n- Search the latest news on rates"
        self.assertEqual(classify_jev_type_heuristic(multi)[0], "complex_multi")

        selector = ThinkingCueSelector(history_size=4)
        all_math_lines = list(THINKING_CUE_BANK["math_calculate"].values())

        # Exhausting all 5 lines in extra_recent still picks a valid line cleanly.
        res = asyncio.run(
            selector.pick(
                None,
                "Calculate 15% of $500 " + ("x" * 1500),  # >1000 chars truncated cleanly
                history=["a" * 400, "b", "c", "d"],
                dialog_mode=True,
                recent_lines=all_math_lines,
                rng=random.Random(7),
            )
        )
        self.assertEqual(res.jev_type, "math_calculate")
        self.assertIn(res.text, all_math_lines)
        self.assertEqual(res.source, "fallback")

        # KnowLine raising an exception falls back cleanly without propagating.
        class _BrokenDecision:
            def is_loaded(self):
                return True

            async def decide(self, payload):
                raise RuntimeError("gpu hiccup")

        fb = asyncio.run(selector.pick(_BrokenDecision(), "Debug this Python function", rng=random.Random(1)))
        self.assertEqual(fb.source, "fallback")
        self.assertEqual(fb.jev_type, "code_technical")

        # KnowLine returning an unknown choice string falls back to best probability key.
        class _WeirdDecision:
            def is_loaded(self):
                return True

            async def decide(self, payload):
                return {
                    "inference_ms": 4.2,
                    "answers": {
                        "jev_type": {"choice": "unknown_cat", "probabilities": {"web_search": 0.9, "casual_direct": 0.1}},
                        "cue_tone": {"choice": "brisk"},
                    },
                }

        recovered = asyncio.run(selector.pick(_WeirdDecision(), "Check the news", rng=random.Random(2)))
        self.assertEqual(recovered.source, "knowline")
        self.assertEqual(recovered.jev_type, "web_search")


class TestMemoryJournalNotepadEdgeCases(unittest.TestCase):
    def test_memory_corrupt_file_tag_cap_category_fallback_and_summary_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            path.write_text("{corrupt json!!!", encoding="utf-8")

            # Corrupt file recovers cleanly to empty store without crashing.
            store = MemoryStore(path)
            self.assertEqual(store.list_items(), [])

            # Unknown category -> "other", duplicate & >10 tags normalized/capped to 10.
            many_tags = [f"Tag_{i}" for i in range(15)] + ["tag_0", "  "]
            saved, created = store.save_item(category="bogus_cat", key="My Key", content="Prefers dark roast", tags=many_tags)
            self.assertTrue(created)
            self.assertEqual(saved["category"], "other")
            self.assertEqual(saved["key"], "my_key")
            self.assertEqual(len(saved["tags"]), 10)

            # Updating by matching (category, key) updates in place and keeps same ID.
            updated, created2 = store.save_item(category="other", key="My Key", content="Prefers light roast")
            self.assertFalse(created2)
            self.assertEqual(updated["id"], saved["id"])
            self.assertEqual(len(store.list_items()), 1)

            # format_summary stays within MAX_SUMMARY_CHARS (and custom tighter limits) even with many long items.
            for i in range(25):
                store.save_item(category="fact", key=f"k_{i}", content=f"Fact {i}: " + ("word " * 40))
            self.assertLessEqual(len(store.format_summary()), MAX_SUMMARY_CHARS)
            self.assertLessEqual(len(store.format_summary(max_chars=250)), 250)

    def test_notepad_and_journal_append_on_new_and_unicode_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            np = NotepadStore(Path(tmp) / "notepad.json")
            # append=True on a brand-new key creates the note cleanly, then appends on second call.
            n1, created_n1 = np.save_note(key="groceries", title="🛒 Groceries", content="Matcha", append=True)
            n2, created_n2 = np.save_note(key="groceries", content="Oat milk", append=True)
            self.assertTrue(created_n1)
            self.assertFalse(created_n2)
            self.assertEqual(n1["id"], n2["id"])
            self.assertIn("Matcha", n2["content"])
            self.assertIn("Oat milk", n2["content"])
            self.assertEqual(len(np.list_notes(query="matcha")), 1)

            jn = JournalStore(Path(tmp) / "journal.json")
            j1, created_j1 = jn.save_entry(entry_date="2026-11-27", title="Daily", content="Morning walk 🌤️", append=True)
            j2, created_j2 = jn.save_entry(entry_id=j1["id"], content="Evening read", append=True)
            self.assertTrue(created_j1)
            self.assertFalse(created_j2)
            self.assertEqual(j1["id"], j2["id"])
            self.assertIn("Morning walk", j2["content"])
            self.assertIn("Evening read", j2["content"])


if __name__ == "__main__":
    unittest.main()
