"""Local persistent personal journal store for private reflections, thoughts, and life notes."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .diagnostics import record

MAX_JOURNAL_ENTRIES = 1000
MAX_JOURNAL_CONTENT_CHARS = 10000

JOURNAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "journal_list",
            "description": (
                "List or search personal journal entries (private reflections, thoughts, feelings, "
                "life events, daily check-ins). Filter optionally by keyword query, tag, mood, or YYYY-MM-DD date range."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive keyword filter matching title, content, mood, or tags.",
                    },
                    "tag": {
                        "type": "string",
                        "description": "Optional tag filter (e.g. 'gratitude', 'health', 'family').",
                    },
                    "mood": {
                        "type": "string",
                        "description": "Optional mood filter (e.g. 'calm', 'energized', 'stressed').",
                    },
                    "date_from": {
                        "type": "string",
                        "description": "Optional inclusive start date (YYYY-MM-DD).",
                    },
                    "date_to": {
                        "type": "string",
                        "description": "Optional inclusive end date (YYYY-MM-DD).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max entries to return (1-100, default 25).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "journal_save",
            "description": (
                "Create or update a personal journal entry (personal notes, daily reflections, feelings, "
                "experiences, gratitude, private thoughts). Provide an existing id to update or append to an entry; "
                "use notepad_save for generic notes and memory_save for lasting preference notes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Optional existing journal entry id to update.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional short heading for the entry (e.g. 'Morning reflection').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Personal journal note text (1-10000 chars).",
                    },
                    "entry_date": {
                        "type": "string",
                        "description": "Optional entry date in YYYY-MM-DD format (defaults to today's local date).",
                    },
                    "mood": {
                        "type": "string",
                        "description": "Optional short mood label (e.g. 'focused', 'grateful', 'tired').",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional short tags (up to 10).",
                    },
                    "append": {
                        "type": "boolean",
                        "description": "When updating an existing entry by id (or today's matching entry_date + title), append content on a new paragraph instead of replacing (default false).",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "journal_delete",
            "description": "Delete a personal journal entry by id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "ID of the journal entry to delete.",
                    },
                },
                "required": ["id"],
            },
        },
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _today_local() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _clean_date(raw: Any, fallback: str | None = None) -> str | None:
    if raw is None or not str(raw).strip():
        return fallback
    val = str(raw).strip()[:10]
    try:
        datetime.strptime(val, "%Y-%m-%d")
        return val
    except ValueError:
        raise ValueError(f"Invalid date '{raw}'. Use YYYY-MM-DD format.")


def _clean_tags(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        t = str(item).strip().lower()[:32]
        if t and t not in out:
            out.append(t)
        if len(out) >= 10:
            break
    return out


class JournalStore:
    """Thread-safe, atomically persisted JSON store for personal journal entries."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (Path(__file__).resolve().parent.parent / "journal.json")
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._entries = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            entries = raw.get("entries", raw) if isinstance(raw, dict) else raw
            if isinstance(entries, list):
                self._entries = [it for it in entries if isinstance(it, dict) and it.get("id") and it.get("content")]
            else:
                self._entries = []
        except Exception as exc:
            record("ERROR", "journal", "store.read_failed", "Could not read the journal store. An empty view was returned.",
                   error=exc, hint="Inspect the JSON file and its permissions before saving new entries.")
            self._entries = []

    def _persist_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "entries": self._entries}, indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=self.path.stem + ".", suffix=".tmp", dir=self.path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, self.path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def list_entries(
        self,
        *,
        query: str | None = None,
        tag: str | None = None,
        mood: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        needle = query.strip().lower() if isinstance(query, str) and query.strip() else None
        tag_filter = tag.strip().lower() if isinstance(tag, str) and tag.strip() else None
        mood_filter = mood.strip().lower() if isinstance(mood, str) and mood.strip() else None
        start_date = _clean_date(date_from, None) if date_from else None
        end_date = _clean_date(date_to, None) if date_to else None
        cap = max(1, min(100, int(limit) if isinstance(limit, int) and not isinstance(limit, bool) else 25))

        with self._lock:
            ordered = sorted(
                self._entries,
                key=lambda it: (str(it.get("entry_date") or ""), str(it.get("updated_at") or "")),
                reverse=True,
            )
            out: list[dict[str, Any]] = []
            for item in ordered:
                d = str(item.get("entry_date") or "")
                if start_date and d < start_date:
                    continue
                if end_date and d > end_date:
                    continue
                if tag_filter and tag_filter not in [str(t).lower() for t in (item.get("tags") or [])]:
                    continue
                if mood_filter and str(item.get("mood") or "").lower() != mood_filter:
                    continue
                if needle:
                    hay = " ".join([
                        str(item.get("title") or ""),
                        str(item.get("content") or ""),
                        str(item.get("mood") or ""),
                        str(item.get("entry_date") or ""),
                        " ".join(item.get("tags") or []),
                    ]).lower()
                    if needle not in hay:
                        continue
                out.append(dict(item))
                if len(out) >= cap:
                    break
            return out

    def save_entry(
        self,
        *,
        content: str | None = None,
        title: str | None = None,
        entry_date: str | None = None,
        mood: str | None = None,
        tags: list[str] | None = None,
        entry_id: str | None = None,
        append: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        now = _utc_now()
        clean_content = str(content).strip()[:MAX_JOURNAL_CONTENT_CHARS] if content is not None else None
        clean_title = str(title).strip()[:120] if title is not None else None
        clean_mood = str(mood).strip()[:40] if mood is not None else None
        clean_date = _clean_date(entry_date, None) if entry_date is not None else None

        with self._lock:
            existing = None
            if entry_id:
                existing = next((it for it in self._entries if it["id"] == entry_id), None)
                if existing is None:
                    raise KeyError(f"Journal entry not found: {entry_id}")

            if existing is not None:
                if clean_content is not None:
                    if not clean_content:
                        raise ValueError("Journal entry content cannot be empty.")
                    if append:
                        combined = (existing.get("content", "").rstrip() + "\n\n" + clean_content).strip()
                        existing["content"] = combined[:MAX_JOURNAL_CONTENT_CHARS]
                    else:
                        existing["content"] = clean_content
                if clean_title is not None:
                    existing["title"] = clean_title or None
                if clean_date is not None:
                    existing["entry_date"] = clean_date
                if clean_mood is not None:
                    existing["mood"] = clean_mood or None
                if tags is not None:
                    existing["tags"] = _clean_tags(tags)
                existing["updated_at"] = now
                self._persist_unlocked()
                return dict(existing), False

            if not clean_content:
                raise ValueError("Journal entry content is required.")
            if len(self._entries) >= MAX_JOURNAL_ENTRIES:
                raise ValueError(f"Journal limit ({MAX_JOURNAL_ENTRIES} entries) reached; delete older entries first.")

            record: dict[str, Any] = {
                "id": "jrn_" + uuid.uuid4().hex[:10],
                "entry_date": clean_date or _today_local(),
                "title": clean_title or None,
                "content": clean_content,
                "mood": clean_mood or None,
                "tags": _clean_tags(tags) if tags is not None else [],
                "created_at": now,
                "updated_at": now,
            }
            self._entries.append(record)
            self._persist_unlocked()
            return dict(record), True

    def delete_entry(self, entry_id: str) -> dict[str, Any]:
        clean_id = str(entry_id or "").strip()
        if not clean_id:
            raise KeyError("Journal entry id is required.")
        with self._lock:
            idx = next((i for i, it in enumerate(self._entries) if it["id"] == clean_id), None)
            if idx is None:
                raise KeyError(f"Journal entry not found: {clean_id}")
            removed = self._entries.pop(idx)
            self._persist_unlocked()
            return dict(removed)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "journal_list":
            entries = self.list_entries(
                query=args.get("query"),
                tag=args.get("tag"),
                mood=args.get("mood"),
                date_from=args.get("date_from"),
                date_to=args.get("date_to"),
                limit=args.get("limit", 25),
            )
            return {"entries": entries, "count": len(entries)}
        if name == "journal_save":
            entry, created = self.save_entry(
                entry_id=args.get("id"),
                title=args.get("title"),
                content=args.get("content"),
                entry_date=args.get("entry_date"),
                mood=args.get("mood"),
                tags=args.get("tags"),
                append=bool(args.get("append", False)),
            )
            return {
                "ok": True,
                "action": "created" if created else "updated",
                "entry": entry,
            }
        if name == "journal_delete":
            removed = self.delete_entry(str(args.get("id") or ""))
            return {"ok": True, "deleted": removed}
        raise ValueError(f"Unknown journal tool: {name}")
