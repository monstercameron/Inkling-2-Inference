import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.memory import MEMORY_TOOLS, MemoryStore


class MemoryStoreAndAPITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "memory.json"
        self.store = MemoryStore(self.path)

    def test_crud_upsert_persistence_and_summary(self):
        # Create preference & reminder
        pref, created = self.store.save_item(category="preference", key="editor", content="Prefers Neovim and Rust examples", tags=["dev"])
        self.assertTrue(created)
        rem, created2 = self.store.save_item(category="reminder", key="dentist", content="Dentist appointment", due_at="2026-12-01T10:00:00")
        self.assertTrue(created2)

        # Upsert by (category, key) updates in place without duplicating
        updated, created3 = self.store.save_item(category="preference", key="editor", content="Prefers VS Code and concise Rust examples")
        self.assertFalse(created3)
        self.assertEqual(updated["id"], pref["id"])
        self.assertEqual(self.store.count(), 2)

        # Reload from disk to verify persistence across restarts
        reloaded = MemoryStore(self.path)
        self.assertEqual(reloaded.count(), 2)
        summary = reloaded.format_summary()
        self.assertIn("editor: Prefers VS Code", summary)
        self.assertIn("Dentist appointment (due 2026-12-01T10:00:00)", summary)

        # Search and mark reminder done
        hits = reloaded.list_items(query="rust")
        self.assertEqual(len(hits), 1)
        reloaded.save_item(item_id=rem["id"], done=True)
        self.assertEqual(len(reloaded.list_items(category="reminder", include_done=False)), 0)
        self.assertEqual(len(reloaded.list_items(category="reminder", include_done=True)), 1)

        # Delete by category + key
        deleted = reloaded.delete_item(category="preference", key="editor")
        self.assertEqual(deleted["id"], pref["id"])
        self.assertEqual(reloaded.count(), 1)

    def test_rest_api_and_tool_routes_with_origin_guard(self):
        with patch("inkling_server.app.memory_store", self.store):
            client = TestClient(app)
            self.addCleanup(client.close)

            # Tools listing
            tools_res = client.get("/api/memory/tools")
            self.assertEqual(tools_res.status_code, 200)
            self.assertEqual(len(tools_res.json()["tools"]), len(MEMORY_TOOLS))

            # Foreign origin blocked on mutating routes
            evil = {"Origin": "https://evil.example"}
            local = {"Origin": "http://127.0.0.1:8297"}
            self.assertEqual(client.post("/api/memory", json={"content": "Likes espresso"}, headers=evil).status_code, 403)
            self.assertEqual(client.post("/api/memory/call", json={"name": "memory_save", "arguments": {"content": "x"}}, headers=evil).status_code, 403)

            # Create via REST
            created = client.post("/api/memory", json={"category": "taste", "key": "coffee", "content": "Loves oat cortados"}, headers=local)
            self.assertEqual(created.status_code, 200)
            item_id = created.json()["item"]["id"]

            # Update via PUT
            upd = client.put(f"/api/memory/{item_id}", json={"content": "Loves double-shot oat cortados"}, headers=local)
            self.assertEqual(upd.status_code, 200)
            self.assertIn("double-shot", upd.json()["summary"])

            # Call via /api/memory/call
            call_res = client.post(
                "/api/memory/call",
                json={"name": "memory_list", "arguments": {"category": "taste"}},
                headers=local,
            )
            self.assertEqual(call_res.status_code, 200)
            self.assertEqual(call_res.json()["count"], 1)

            # Delete via REST
            del_res = client.delete(f"/api/memory/{item_id}", headers=local)
            self.assertEqual(del_res.status_code, 200)
            self.assertEqual(client.get("/api/memory").json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
