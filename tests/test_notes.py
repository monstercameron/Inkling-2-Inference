import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.journal import JOURNAL_TOOLS, JournalStore
from inkling_server.notepad import NOTEPAD_TOOLS, NotepadStore


class JournalAndNotepadStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.journal = JournalStore(Path(self.tmp.name) / "journal.json")
        self.notepad = NotepadStore(Path(self.tmp.name) / "notepad.json")

    def test_journal_crud_append_filter_and_persistence(self):
        entry, created = self.journal.save_entry(
            title="Morning reflection",
            content="Slept well and felt energized on my walk.",
            entry_date="2026-11-27",
            mood="energized",
            tags=["health", "morning"],
        )
        self.assertTrue(created)
        self.assertEqual(entry["entry_date"], "2026-11-27")

        # Append update
        updated, created2 = self.journal.save_entry(
            entry_id=entry["id"],
            content="Evening update: wrapped up a big coding milestone.",
            append=True,
        )
        self.assertFalse(created2)
        self.assertIn("Slept well", updated["content"])
        self.assertIn("Evening update", updated["content"])

        # Add an older entry and test filtering/sorting
        older, _ = self.journal.save_entry(
            title="Quiet Sunday",
            content="Read a book by the window.",
            entry_date="2026-11-20",
            mood="calm",
            tags=["reading"],
        )

        reloaded = JournalStore(self.journal.path)
        self.assertEqual(reloaded.count(), 2)
        all_entries = reloaded.list_entries()
        self.assertEqual(all_entries[0]["id"], entry["id"])
        self.assertEqual(len(reloaded.list_entries(mood="calm")), 1)
        self.assertEqual(len(reloaded.list_entries(date_from="2026-11-25")), 1)
        self.assertEqual(len(reloaded.list_entries(query="milestone")), 1)

        removed = reloaded.delete_entry(older["id"])
        self.assertEqual(removed["id"], older["id"])
        self.assertEqual(reloaded.count(), 1)

    def test_notepad_crud_upsert_append_pin_and_persistence(self):
        note, created = self.notepad.save_note(
            key="grocery_list",
            title="Groceries",
            content="- Oat milk\n- Spinach",
            tags=["errands"],
            pinned=True,
        )
        self.assertTrue(created)

        # Upsert + append by key
        appended, created2 = self.notepad.save_note(
            key="grocery_list",
            content="- Sourdough bread",
            append=True,
        )
        self.assertFalse(created2)
        self.assertEqual(appended["id"], note["id"])
        self.assertIn("Oat milk", appended["content"])
        self.assertIn("Sourdough bread", appended["content"])

        # Second unpinned note should sort below pinned note
        other, _ = self.notepad.save_note(
            title="Release checklist",
            content="Run unit tests and tag release.",
            tags=["work"],
            pinned=False,
        )
        reloaded = NotepadStore(self.notepad.path)
        listed = reloaded.list_notes()
        self.assertEqual(listed[0]["id"], note["id"])
        self.assertEqual(len(reloaded.list_notes(pinned_only=True)), 1)
        self.assertEqual(len(reloaded.list_notes(tag="work")), 1)

        removed = reloaded.delete_note(key="grocery_list")
        self.assertEqual(removed["id"], note["id"])
        self.assertEqual(reloaded.count(), 1)
        reloaded.delete_note(note_id=other["id"])
        self.assertEqual(reloaded.count(), 0)

    def test_rest_and_tool_routes_with_origin_guard(self):
        with patch("inkling_server.app.journal_store", self.journal), patch("inkling_server.app.notepad_store", self.notepad):
            client = TestClient(app)
            self.addCleanup(client.close)

            evil = {"Origin": "https://evil.example"}
            local = {"Origin": "http://127.0.0.1:8297"}

            # Tool schemas
            jtools = client.get("/api/journal/tools").json()["tools"]
            ntools = client.get("/api/notepad/tools").json()["tools"]
            self.assertEqual([t["function"]["name"] for t in jtools], [t["function"]["name"] for t in JOURNAL_TOOLS])
            self.assertEqual([t["function"]["name"] for t in ntools], [t["function"]["name"] for t in NOTEPAD_TOOLS])

            # Foreign origin blocked on mutating routes
            self.assertEqual(client.post("/api/journal", json={"content": "x"}, headers=evil).status_code, 403)
            self.assertEqual(client.post("/api/journal/call", json={"name": "journal_save", "arguments": {"content": "x"}}, headers=evil).status_code, 403)
            self.assertEqual(client.post("/api/notepad", json={"content": "x"}, headers=evil).status_code, 403)
            self.assertEqual(client.post("/api/notepad/call", json={"name": "notepad_save", "arguments": {"content": "x"}}, headers=evil).status_code, 403)

            # Journal tool round-trip
            j_save = client.post(
                "/api/journal/call",
                json={"name": "journal_save", "arguments": {"title": "Check-in", "content": "Feeling calm today.", "mood": "calm"}},
                headers=local,
            )
            self.assertEqual(j_save.status_code, 200)
            jid = j_save.json()["entry"]["id"]
            self.assertEqual(client.get("/api/journal").json()["count"], 1)
            self.assertEqual(client.delete(f"/api/journal/{jid}", headers=local).status_code, 200)
            self.assertEqual(client.get("/api/journal").json()["count"], 0)

            # Notepad tool round-trip
            n_save = client.post(
                "/api/notepad/call",
                json={"name": "notepad_save", "arguments": {"key": "ideas", "title": "Ideas", "content": "Build a quick timer"}},
                headers=local,
            )
            self.assertEqual(n_save.status_code, 200)
            n_list = client.post(
                "/api/notepad/call",
                json={"name": "notepad_list", "arguments": {"query": "timer"}},
                headers=local,
            )
            self.assertEqual(n_list.status_code, 200)
            self.assertEqual(n_list.json()["count"], 1)
            n_del = client.post(
                "/api/notepad/call",
                json={"name": "notepad_delete", "arguments": {"key": "ideas"}},
                headers=local,
            )
            self.assertEqual(n_del.status_code, 200)
            self.assertEqual(client.get("/api/notepad").json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
