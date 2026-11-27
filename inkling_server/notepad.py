"""Local persistent notepad store for generic notes, scratchpads, checklists, and drafts."""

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

MAX_NOTEPAD_NOTES = 1000
MAX_NOTEPAD_CONTENT_CHARS = 20000

NOTEPAD_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "notepad_list",
            "description": (
                "List or search generic notes in the notepad (scratchpads, checklists, meeting notes, "
                "ideas, drafts, recipes, snippets, shopping lists, reference notes). Returns pinned notes first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive keyword filter matching title, key, content, or tags.",
                    },
                    "tag": {
                        "type": "string",
                        "description": "Optional tag filter (e.g. 'work', 'recipe', 'todo').",
                    },
                    "pinned_only": {
                        "type": "boolean",
                        "description": "Return only pinned notes (default false).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max notes to return (1-100, default 30).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notepad_save",
            "description": (
                "Create or update a generic note in the notepad (scratchpads, lists, drafts, meeting notes, "
                "ideas, snippets, general info). Provide an existing id or stable key slug to update in place "
                "(or append=true to append text). Use journal_save for personal reflections and memory_save for preference notes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Optional existing note id to update.",
                    },
                    "key": {
                        "type": "string",
                        "description": "Optional short stable slug (e.g. 'grocery_list', 'sprint_notes') for easy updates.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional note title (e.g. 'Grocery List', 'Meeting Notes').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Generic note body text (1-20000 chars).",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional short tags (up to 10).",
                    },
                    "pinned": {
                        "type": "boolean",
                        "description": "Pin/unpin this note to the top of notepad_list.",
                    },
                    "append": {
                        "type": "boolean",
                        "description": "When updating an existing note (matched by id or key), append content instead of replacing (default false).",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notepad_delete",
            "description": "Delete a generic note from the notepad by id or key.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "ID of the note to delete.",
                    },
                    "key": {
                        "type": "string",
                        "description": "Key slug of the note to delete (used if id is omitted).",
                    },
                },
            },
        },
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_key(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().lower().replace(" ", "_")[:64]
    return text or None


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


class NotepadStore:
    """Thread-safe, atomically persisted JSON store for generic notepad notes."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (Path(__file__).resolve().parent.parent / "notepad.json")
        self._lock = threading.Lock()
        self._notes: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._notes = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            notes = raw.get("notes", raw) if isinstance(raw, dict) else raw
            if isinstance(notes, list):
                self._notes = [it for it in notes if isinstance(it, dict) and it.get("id") and it.get("content")]
            else:
                self._notes = []
        except Exception as exc:
            record("ERROR", "notepad", "store.read_failed", "Could not read the notepad store. An empty view was returned.",
                   error=exc, hint="Inspect the JSON file and its permissions before saving new entries.")
            self._notes = []

    def _persist_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "notes": self._notes}, indent=2, ensure_ascii=False)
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
            return len(self._notes)

    def list_notes(
        self,
        *,
        query: str | None = None,
        tag: str | None = None,
        pinned_only: bool = False,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        needle = query.strip().lower() if isinstance(query, str) and query.strip() else None
        tag_filter = tag.strip().lower() if isinstance(tag, str) and tag.strip() else None
        cap = max(1, min(100, int(limit) if isinstance(limit, int) and not isinstance(limit, bool) else 30))

        with self._lock:
            ordered = sorted(
                self._notes,
                key=lambda it: (1 if it.get("pinned") else 0, str(it.get("updated_at") or "")),
                reverse=True,
            )
            out: list[dict[str, Any]] = []
            for item in ordered:
                if pinned_only and not item.get("pinned"):
                    continue
                if tag_filter and tag_filter not in [str(t).lower() for t in (item.get("tags") or [])]:
                    continue
                if needle:
                    hay = " ".join([
                        str(item.get("title") or ""),
                        str(item.get("key") or ""),
                        str(item.get("content") or ""),
                        " ".join(item.get("tags") or []),
                    ]).lower()
                    if needle not in hay:
                        continue
                out.append(dict(item))
                if len(out) >= cap:
                    break
            return out

    def save_note(
        self,
        *,
        content: str | None = None,
        title: str | None = None,
        key: str | None = None,
        tags: list[str] | None = None,
        pinned: bool | None = None,
        note_id: str | None = None,
        append: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        now = _utc_now()
        clean_key = _clean_key(key)
        clean_title = str(title).strip()[:120] if title is not None else None
        clean_content = str(content).strip()[:MAX_NOTEPAD_CONTENT_CHARS] if content is not None else None

        with self._lock:
            existing = None
            if note_id:
                existing = next((it for it in self._notes if it["id"] == note_id), None)
                if existing is None:
                    raise KeyError(f"Notepad note not found: {note_id}")
            elif clean_key:
                existing = next((it for it in self._notes if it.get("key") == clean_key), None)

            if existing is not None:
                if clean_content is not None:
                    if not clean_content:
                        raise ValueError("Note content cannot be empty.")
                    if append:
                        combined = (existing.get("content", "").rstrip() + "\n" + clean_content).strip()
                        existing["content"] = combined[:MAX_NOTEPAD_CONTENT_CHARS]
                    else:
                        existing["content"] = clean_content
                if clean_title is not None:
                    existing["title"] = clean_title or None
                if key is not None:
                    existing["key"] = clean_key
                if tags is not None:
                    existing["tags"] = _clean_tags(tags)
                if pinned is not None:
                    existing["pinned"] = bool(pinned)
                existing["updated_at"] = now
                self._persist_unlocked()
                return dict(existing), False

            if not clean_content:
                raise ValueError("Note content is required.")
            if len(self._notes) >= MAX_NOTEPAD_NOTES:
                raise ValueError(f"Notepad limit ({MAX_NOTEPAD_NOTES} notes) reached; delete older notes first.")

            record: dict[str, Any] = {
                "id": "note_" + uuid.uuid4().hex[:10],
                "key": clean_key,
                "title": clean_title or None,
                "content": clean_content,
                "tags": _clean_tags(tags) if tags is not None else [],
                "pinned": bool(pinned) if pinned is not None else False,
                "created_at": now,
                "updated_at": now,
            }
            self._notes.append(record)
            self._persist_unlocked()
            return dict(record), True

    def delete_note(self, *, note_id: str | None = None, key: str | None = None) -> dict[str, Any]:
        clean_id = str(note_id or "").strip()
        clean_key = _clean_key(key)
        with self._lock:
            idx = None
            if clean_id:
                idx = next((i for i, it in enumerate(self._notes) if it["id"] == clean_id), None)
            elif clean_key:
                idx = next((i for i, it in enumerate(self._notes) if it.get("key") == clean_key), None)
            if idx is None:
                raise KeyError("Matching notepad note not found.")
            removed = self._notes.pop(idx)
            self._persist_unlocked()
            return dict(removed)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "notepad_list":
            notes = self.list_notes(
                query=args.get("query"),
                tag=args.get("tag"),
                pinned_only=bool(args.get("pinned_only", False)),
                limit=args.get("limit", 30),
            )
            return {"notes": notes, "count": len(notes)}
        if name == "notepad_save":
            note, created = self.save_note(
                note_id=args.get("id"),
                key=args.get("key"),
                title=args.get("title"),
                content=args.get("content"),
                tags=args.get("tags"),
                pinned=args.get("pinned"),
                append=bool(args.get("append", False)),
            )
            return {
                "ok": True,
                "action": "created" if created else "updated",
                "note": note,
            }
        if name == "notepad_delete":
            removed = self.delete_note(note_id=args.get("id"), key=args.get("key"))
            return {"ok": True, "deleted": removed}
        raise ValueError(f"Unknown notepad tool: {name}")
