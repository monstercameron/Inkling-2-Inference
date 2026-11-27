import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from inkling_server import app as app_mod
from inkling_server.threads import ThreadStore


def _sample_thread(tid: str, *, title: str = "Chat", updated_at: int = 1000, msg_count: int = 1, archived: bool = False):
    return {
        "id": tid,
        "title": title,
        "title_custom": False,
        "title_refined": False,
        "archived": archived,
        "created_at": 1000,
        "updated_at": updated_at,
        "messages": [
            {"id": f"m{i}", "role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
            for i in range(msg_count)
        ],
    }


class ThreadStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "threads.db"
        self.store = ThreadStore(self.db_path)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def test_upsert_list_since_rev_and_persistence(self):
        initial = self.store.list_threads()
        self.assertEqual(initial["rev"], 0)
        self.assertEqual(initial["threads"], [])

        up = self.store.upsert_thread(_sample_thread("t1", title="Desktop chat", updated_at=2000, msg_count=2))
        self.assertTrue(up["ok"])
        self.assertTrue(up["changed"])
        self.assertEqual(up["rev"], 1)

        # Unchanged poll short-circuits with changed=False
        unchanged = self.store.list_threads(since_rev=1)
        self.assertFalse(unchanged["changed"])
        self.assertEqual(unchanged["rev"], 1)
        self.assertNotIn("threads", unchanged)

        # Re-upserting identical data is a no-op (does not bump rev)
        dup = self.store.upsert_thread(_sample_thread("t1", title="Desktop chat", updated_at=2000, msg_count=2))
        self.assertFalse(dup["changed"])
        self.assertEqual(dup["rev"], 1)

        # Empty starter thread is ignored so it doesn't pollute shared sync
        empty = self.store.upsert_thread(_sample_thread("draft", updated_at=3000, msg_count=0))
        self.assertFalse(empty["changed"])
        self.assertEqual(self.store.count(), 1)

        # Reopen from disk to confirm SQLite WAL persistence
        self.store.close()
        self.store = ThreadStore(self.db_path)
        reloaded = self.store.list_threads()
        self.assertEqual(reloaded["rev"], 1)
        self.assertEqual(len(reloaded["threads"]), 1)
        self.assertEqual(reloaded["threads"][0]["title"], "Desktop chat")

    def test_lww_conflict_resolution_and_tombstone_resurrection(self):
        self.store.upsert_thread(_sample_thread("t1", title="V2", updated_at=2000, msg_count=2))
        # Stale upload does not overwrite newer thread
        stale = self.store.upsert_thread(_sample_thread("t1", title="V1", updated_at=1500, msg_count=1))
        self.assertFalse(stale["changed"])
        self.assertEqual(stale["thread"]["title"], "V2")

        # Same timestamp tie breaks in favor of more messages
        tie = self.store.upsert_thread(_sample_thread("t1", title="V2+", updated_at=2000, msg_count=3))
        self.assertTrue(tie["changed"])
        self.assertEqual(len(tie["thread"]["messages"]), 3)

        # Delete creates tombstone
        deleted = self.store.delete_thread("t1", deleted_at_ms=2500)
        self.assertTrue(deleted["changed"])
        snap = self.store.list_threads()
        self.assertEqual(snap["threads"], [])
        self.assertIn("t1", snap["deleted_ids"])

        # Older offline upload cannot resurrect a deleted thread
        old_res = self.store.upsert_thread(_sample_thread("t1", title="Old", updated_at=2400, msg_count=3))
        self.assertFalse(old_res["changed"])
        self.assertIsNone(old_res["thread"])

        # Newer Undo/edit resurrects the thread
        undo = self.store.upsert_thread(_sample_thread("t1", title="Restored", updated_at=2600, msg_count=3))
        self.assertTrue(undo["changed"])
        snap2 = self.store.list_threads()
        self.assertEqual(len(snap2["threads"]), 1)
        self.assertEqual(snap2["threads"][0]["title"], "Restored")
        self.assertEqual(snap2["deleted_ids"], [])

    def test_batch_sync_merges_two_devices(self):
        # Device A pushes its thread
        self.store.sync_batch(threads=[_sample_thread("t_desk", title="Desk", updated_at=1000, msg_count=2)])
        # Device B syncs its own thread + an update to t_desk
        res = self.store.sync_batch(
            threads=[
                _sample_thread("t_mob", title="Phone", updated_at=3000, msg_count=2),
                _sample_thread("t_desk", title="Desk updated on phone", updated_at=2000, msg_count=4),
            ]
        )
        self.assertTrue(res["changed"])
        ids = [t["id"] for t in res["threads"]]
        self.assertEqual(ids, ["t_mob", "t_desk"])
        self.assertEqual(len(res["threads"][1]["messages"]), 4)


class ThreadSyncApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_store = app_mod.thread_store
        app_mod.thread_store = ThreadStore(Path(self._tmp.name) / "api_threads.db")
        self.client = TestClient(app_mod.app)

    def tearDown(self):
        app_mod.thread_store.close()
        app_mod.thread_store = self._orig_store
        self._tmp.cleanup()

    def test_api_sync_crud_and_csrf_guard(self):
        # Foreign origin rejected with 403
        bad = self.client.post(
            "/api/threads/sync",
            json={"threads": [_sample_thread("t1")]},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(bad.status_code, 403)

        # PUT thread from desktop
        put_res = self.client.put(
            "/api/threads/t_desk",
            json=_sample_thread("t_desk", title="From Desktop", updated_at=1000, msg_count=2),
        )
        self.assertEqual(put_res.status_code, 200)
        rev1 = put_res.json()["rev"]
        self.assertGreaterEqual(rev1, 1)

        # GET unchanged with since_rev
        poll = self.client.get(f"/api/threads?since_rev={rev1}")
        self.assertEqual(poll.status_code, 200)
        self.assertFalse(poll.json()["changed"])

        # POST sync from mobile merges both
        sync_res = self.client.post(
            "/api/threads/sync",
            json={"threads": [_sample_thread("t_mob", title="From Mobile", updated_at=2000, msg_count=2)]},
        )
        self.assertEqual(sync_res.status_code, 200)
        body = sync_res.json()
        self.assertTrue(body["changed"])
        self.assertEqual([t["id"] for t in body["threads"]], ["t_mob", "t_desk"])

        # DELETE thread propagates tombstone
        del_res = self.client.delete("/api/threads/t_desk")
        self.assertEqual(del_res.status_code, 200)
        after = self.client.get("/api/threads").json()
        self.assertEqual([t["id"] for t in after["threads"]], ["t_mob"])
        self.assertIn("t_desk", after["deleted_ids"])


if __name__ == "__main__":
    unittest.main()
