"""SQLite-backed cross-device chat thread sync store for Inkling Studio.

Both Desktop (inkling-web / InklingStudio desktop) and Mobile (Inkling Remote
PWA via internal/remote gateway) talk to the same local Studio FastAPI server.
This module persists non-empty chat threads and deletion tombstones in SQLite
WAL mode with a monotonic revision counter (`rev`) so clients can:

- Push individual thread updates (`PUT /api/threads/{id}`) and deletes
  (`DELETE /api/threads/{id}`) as soon as edits occur.
- Perform bidirectional initial/reconnect reconciliation (`POST /api/threads/sync`)
  using Last-Write-Wins (by `updated_at`, tie-broken by message count) with
  tombstone resurrection when an edit or Undo has a newer timestamp.
- Poll cheaply (`GET /api/threads?since_rev=<rev>`) — returning a tiny
  `{"rev": N, "changed": false}` payload whenever nothing changed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_THREADS_DB_PATH = Path(__file__).resolve().parent.parent / "threads.db"

MAX_THREAD_ID_LEN = 128
MAX_TITLE_LEN = 500
MAX_MESSAGES_PER_THREAD = 2000
MAX_BATCH_THREADS = 500


def _now_ms() -> int:
    return int(time.time() * 1000)


def _clean_id(raw: Any) -> str:
    value = str(raw or "").strip()
    if not value or len(value) > MAX_THREAD_ID_LEN:
        raise ValueError("Invalid thread id.")
    return value


def _normalize_thread(raw: dict[str, Any], *, forced_id: str | None = None) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Thread payload must be a JSON object.")
    tid = _clean_id(forced_id if forced_id is not None else raw.get("id"))
    title = str(raw.get("title") or "").strip()[:MAX_TITLE_LEN]
    title_custom = bool(raw.get("title_custom", False))
    title_refined = bool(raw.get("title_refined", False))
    archived = bool(raw.get("archived", False))

    now = _now_ms()
    try:
        created_at = int(raw.get("created_at") or 0)
    except (TypeError, ValueError):
        created_at = 0
    try:
        updated_at = int(raw.get("updated_at") or 0)
    except (TypeError, ValueError):
        updated_at = 0
    if created_at <= 0:
        created_at = updated_at if updated_at > 0 else now
    if updated_at <= 0:
        updated_at = created_at

    messages_raw = raw.get("messages")
    if messages_raw is None:
        messages: list[dict[str, Any]] = []
    elif isinstance(messages_raw, list):
        messages = [m for m in messages_raw[:MAX_MESSAGES_PER_THREAD] if isinstance(m, dict)]
    else:
        raise ValueError("Thread messages must be a list.")

    return {
        "id": tid,
        "title": title,
        "title_custom": title_custom,
        "title_refined": title_refined,
        "archived": archived,
        "created_at": created_at,
        "updated_at": updated_at,
        "messages": messages,
    }


def _row_to_thread(row: sqlite3.Row) -> dict[str, Any]:
    try:
        messages = json.loads(row["messages_json"] or "[]")
        if not isinstance(messages, list):
            messages = []
    except Exception:
        messages = []
    return {
        "id": row["id"],
        "title": row["title"],
        "title_custom": bool(row["title_custom"]),
        "title_refined": bool(row["title_refined"]),
        "archived": bool(row["archived"]),
        "created_at": int(row["created_at"]),
        "updated_at": int(row["updated_at"]),
        "messages": messages,
    }


def _same_thread_content(row: sqlite3.Row, inc: dict[str, Any], inc_json: str) -> bool:
    return (
        row["title"] == inc["title"]
        and bool(row["title_custom"]) == inc["title_custom"]
        and bool(row["title_refined"]) == inc["title_refined"]
        and bool(row["archived"]) == inc["archived"]
        and int(row["created_at"]) == inc["created_at"]
        and int(row["updated_at"]) == inc["updated_at"]
        and row["messages_json"] == inc_json
    )


class ThreadStore:
    """Thread-safe SQLite WAL store for cross-device chat thread sync."""

    def __init__(self, path: str | Path = DEFAULT_THREADS_DB_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conn = self._open()

    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sync_meta (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO sync_meta(key, value) VALUES ('rev', 0);

            CREATE TABLE IF NOT EXISTS threads (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                title_custom INTEGER NOT NULL DEFAULT 0,
                title_refined INTEGER NOT NULL DEFAULT 0,
                archived INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL DEFAULT 0,
                deleted_at INTEGER NOT NULL DEFAULT 0,
                messages_json TEXT NOT NULL DEFAULT '[]',
                rev INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_threads_active_updated
                ON threads(deleted_at, updated_at DESC);
            """
        )
        conn.commit()
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open()
        return self._conn

    def _get_rev(self) -> int:
        row = self._ensure_conn().execute("SELECT value FROM sync_meta WHERE key = 'rev'").fetchone()
        return int(row["value"]) if row else 0

    def _bump_rev(self) -> int:
        next_rev = self._get_rev() + 1
        self._ensure_conn().execute("UPDATE sync_meta SET value = ? WHERE key = 'rev'", (next_rev,))
        return next_rev

    def current_rev(self) -> int:
        with self._lock:
            return self._get_rev()

    def count(self) -> int:
        with self._lock:
            row = self._ensure_conn().execute("SELECT COUNT(*) AS n FROM threads WHERE deleted_at = 0").fetchone()
            return int(row["n"]) if row else 0

    def _snapshot(self) -> tuple[list[dict[str, Any]], list[str]]:
        conn = self._ensure_conn()
        active_rows = conn.execute(
            """
            SELECT id, title, title_custom, title_refined, archived,
                   created_at, updated_at, messages_json
            FROM threads
            WHERE deleted_at = 0
            ORDER BY updated_at DESC, created_at DESC
            """
        ).fetchall()
        deleted_rows = conn.execute(
            "SELECT id FROM threads WHERE deleted_at > 0 ORDER BY deleted_at DESC"
        ).fetchall()
        return [_row_to_thread(r) for r in active_rows], [r["id"] for r in deleted_rows]

    def list_threads(self, *, since_rev: int = 0) -> dict[str, Any]:
        with self._lock:
            cur_rev = self._get_rev()
            if since_rev > 0 and since_rev == cur_rev:
                return {"rev": cur_rev, "changed": False}
            threads, deleted_ids = self._snapshot()
            return {
                "rev": cur_rev,
                "changed": True,
                "threads": threads,
                "deleted_ids": deleted_ids,
            }

    def _apply_upsert(self, inc: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        """Merge a normalized thread inside an active lock. Returns (changed, winning_thread_or_None_if_deleted)."""
        if len(inc["messages"]) == 0:
            # Empty starter/draft tabs stay client-local until the user sends a message.
            return False, None

        conn = self._ensure_conn()
        inc_json = json.dumps(inc["messages"], ensure_ascii=False, separators=(",", ":"))
        existing = conn.execute("SELECT * FROM threads WHERE id = ?", (inc["id"],)).fetchone()

        if existing is None:
            rev = self._bump_rev()
            conn.execute(
                """
                INSERT INTO threads(
                    id, title, title_custom, title_refined, archived,
                    created_at, updated_at, deleted_at, messages_json, rev
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    inc["id"],
                    inc["title"],
                    int(inc["title_custom"]),
                    int(inc["title_refined"]),
                    int(inc["archived"]),
                    inc["created_at"],
                    inc["updated_at"],
                    inc_json,
                    rev,
                ),
            )
            return True, inc

        existing_deleted = int(existing["deleted_at"])
        if existing_deleted > 0:
            # Only resurrect if the incoming edit/Undo is strictly newer than the tombstone.
            if inc["updated_at"] <= existing_deleted:
                return False, None
            rev = self._bump_rev()
            conn.execute(
                """
                UPDATE threads
                SET title = ?, title_custom = ?, title_refined = ?, archived = ?,
                    created_at = ?, updated_at = ?, deleted_at = 0, messages_json = ?, rev = ?
                WHERE id = ?
                """,
                (
                    inc["title"],
                    int(inc["title_custom"]),
                    int(inc["title_refined"]),
                    int(inc["archived"]),
                    inc["created_at"],
                    inc["updated_at"],
                    inc_json,
                    rev,
                    inc["id"],
                ),
            )
            return True, inc

        if _same_thread_content(existing, inc, inc_json):
            return False, _row_to_thread(existing)

        existing_updated = int(existing["updated_at"])
        should_accept = False
        if inc["updated_at"] > existing_updated:
            should_accept = True
        elif inc["updated_at"] == existing_updated:
            try:
                existing_msgs = json.loads(existing["messages_json"] or "[]")
                existing_len = len(existing_msgs) if isinstance(existing_msgs, list) else 0
            except Exception:
                existing_len = 0
            if len(inc["messages"]) > existing_len:
                should_accept = True
            elif len(inc["messages"]) == existing_len and (
                inc["title"] != existing["title"]
                or inc["archived"] != bool(existing["archived"])
                or inc["title_custom"] != bool(existing["title_custom"])
                or inc["title_refined"] != bool(existing["title_refined"])
                or inc_json != existing["messages_json"]
            ):
                should_accept = True

        if not should_accept:
            return False, _row_to_thread(existing)

        rev = self._bump_rev()
        conn.execute(
            """
            UPDATE threads
            SET title = ?, title_custom = ?, title_refined = ?, archived = ?,
                created_at = ?, updated_at = ?, deleted_at = 0, messages_json = ?, rev = ?
            WHERE id = ?
            """,
            (
                inc["title"],
                int(inc["title_custom"]),
                int(inc["title_refined"]),
                int(inc["archived"]),
                min(int(existing["created_at"]), inc["created_at"]) if int(existing["created_at"]) > 0 else inc["created_at"],
                inc["updated_at"],
                inc_json,
                rev,
                inc["id"],
            ),
        )
        return True, inc

    def _apply_delete(self, thread_id: str, deleted_at_ms: int | None = None) -> bool:
        tid = _clean_id(thread_id)
        conn = self._ensure_conn()
        existing = conn.execute(
            "SELECT updated_at, deleted_at FROM threads WHERE id = ?", (tid,)
        ).fetchone()
        now = _now_ms()
        if deleted_at_ms is not None and deleted_at_ms > 0:
            del_ts = int(deleted_at_ms)
        else:
            existing_updated = int(existing["updated_at"]) if existing else 0
            del_ts = max(now, existing_updated + 1)

        if existing is None:
            rev = self._bump_rev()
            conn.execute(
                """
                INSERT INTO threads(
                    id, title, title_custom, title_refined, archived,
                    created_at, updated_at, deleted_at, messages_json, rev
                ) VALUES (?, '', 0, 0, 0, ?, ?, ?, '[]', ?)
                """,
                (tid, del_ts, del_ts, del_ts, rev),
            )
            return True

        existing_deleted = int(existing["deleted_at"])
        existing_updated = int(existing["updated_at"])
        if existing_deleted > 0:
            if del_ts > existing_deleted:
                rev = self._bump_rev()
                conn.execute(
                    "UPDATE threads SET deleted_at = ?, rev = ? WHERE id = ?",
                    (del_ts, rev, tid),
                )
                return True
            return False

        if del_ts < existing_updated:
            # Older tombstone does not delete a thread updated more recently.
            return False

        rev = self._bump_rev()
        conn.execute(
            """
            UPDATE threads
            SET deleted_at = ?, updated_at = ?, messages_json = '[]', rev = ?
            WHERE id = ?
            """,
            (del_ts, max(existing_updated, del_ts), rev, tid),
        )
        return True

    def upsert_thread(self, payload: dict[str, Any], *, thread_id: str | None = None) -> dict[str, Any]:
        inc = _normalize_thread(payload, forced_id=thread_id)
        with self._lock:
            changed, saved = self._apply_upsert(inc)
            if changed:
                self._ensure_conn().commit()
            return {
                "ok": True,
                "rev": self._get_rev(),
                "changed": changed,
                "thread": saved,
            }

    def delete_thread(self, thread_id: str, *, deleted_at_ms: int | None = None) -> dict[str, Any]:
        tid = _clean_id(thread_id)
        with self._lock:
            changed = self._apply_delete(tid, deleted_at_ms=deleted_at_ms)
            if changed:
                self._ensure_conn().commit()
            return {
                "ok": True,
                "rev": self._get_rev(),
                "changed": changed,
                "deleted_id": tid,
            }

    def sync_batch(
        self,
        threads: list[dict[str, Any]] | None = None,
        deleted_ids: list[str] | None = None,
        *,
        since_rev: int = 0,
    ) -> dict[str, Any]:
        incoming_threads = list(threads or [])[:MAX_BATCH_THREADS]
        incoming_deletes = list(deleted_ids or [])[:MAX_BATCH_THREADS]
        normalized = [_normalize_thread(item) for item in incoming_threads]

        with self._lock:
            any_change = False
            for raw_id in incoming_deletes:
                try:
                    tid = _clean_id(raw_id)
                except ValueError:
                    continue
                if self._apply_delete(tid):
                    any_change = True

            for item in normalized:
                changed, _ = self._apply_upsert(item)
                if changed:
                    any_change = True

            if any_change:
                self._ensure_conn().commit()

            cur_rev = self._get_rev()
            if not any_change and since_rev > 0 and since_rev == cur_rev:
                return {"rev": cur_rev, "changed": False}
            all_threads, all_deleted = self._snapshot()
            return {
                "rev": cur_rev,
                "changed": True,
                "threads": all_threads,
                "deleted_ids": all_deleted,
            }
