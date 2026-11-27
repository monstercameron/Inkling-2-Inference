"""Local persistent memory store for user preferences, tastes, reminders, and facts."""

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

VALID_CATEGORIES = ("preference", "taste", "reminder", "fact", "project", "other")
MAX_MEMORY_ITEMS = 500
MAX_SUMMARY_CHARS = 3200

MEMORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "memory_list",
            "description": "List or search saved persistent user preference notes (preferences, tastes, communication style, recurring reminders, lasting facts/projects).",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": list(VALID_CATEGORIES),
                        "description": "Optional category filter.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive keyword filter matching key, content, or tags.",
                    },
                    "include_done": {
                        "type": "boolean",
                        "description": "Include completed reminders (default false).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max items to return (1-100, default 50).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_save",
            "description": "Create or update a persistent preference note about the user (preference, taste, style, recurring reminder, or lasting fact/project). Provide an existing id or matching (category, key) to update in place. Use journal_save for personal diary/reflection notes and notepad_save for generic notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Optional existing memory id to update.",
                    },
                    "category": {
                        "type": "string",
                        "enum": list(VALID_CATEGORIES),
                        "description": "Category: preference, taste, reminder, fact, project, or other.",
                    },
                    "key": {
                        "type": "string",
                        "description": "Short stable slug/label (e.g. 'coding_style', 'coffee', 'dentist_appt') so future updates overwrite cleanly.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Concise, clear statement to remember (1-1000 chars).",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional short tags (e.g. ['rust', 'food']).",
                    },
                    "due_at": {
                        "type": "string",
                        "description": "Optional ISO date/time string for reminders (e.g. '2026-11-27T09:00:00').",
                    },
                    "done": {
                        "type": "boolean",
                        "description": "Mark a reminder as done/undone.",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_delete",
            "description": "Delete a saved user preference note by id, or by category + key, when the user asks to forget something or it is no longer relevant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "ID of the memory to delete.",
                    },
                    "category": {
                        "type": "string",
                        "enum": list(VALID_CATEGORIES),
                        "description": "Category (used with key if id is omitted).",
                    },
                    "key": {
                        "type": "string",
                        "description": "Key slug to delete (used with optional category if id is omitted).",
                    },
                },
            },
        },
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_category(raw: Any) -> str:
    val = str(raw or "preference").strip().lower()
    return val if val in VALID_CATEGORIES else "other"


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


class MemoryStore:
    """Thread-safe, atomically persisted JSON store for user memories."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (Path(__file__).resolve().parent.parent / "memory.json")
        self._lock = threading.Lock()
        self._items: list[dict[str, Any]] = []
        self._summary_cache: str | None = None
        self._load()

    def _load(self) -> None:
        self._summary_cache = None
        if not self.path.is_file():
            self._items = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("items", raw) if isinstance(raw, dict) else raw
            if isinstance(items, list):
                self._items = [it for it in items if isinstance(it, dict) and it.get("id") and it.get("content")]
            else:
                self._items = []
        except Exception as exc:
            record("ERROR", "memory", "store.read_failed", "Could not read the memory store. An empty view was returned.",
                   error=exc, hint="Inspect the JSON file and its permissions before saving new entries.")
            self._items = []

    def _persist_unlocked(self) -> None:
        self._summary_cache = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "items": self._items}, indent=2, ensure_ascii=False)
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
            return len(self._items)

    def list_items(
        self,
        category: str | None = None,
        query: str | None = None,
        include_done: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        cat = category.strip().lower() if isinstance(category, str) and category.strip() else None
        needle = query.strip().lower() if isinstance(query, str) and query.strip() else None
        cap = max(1, min(200, int(limit) if isinstance(limit, int) and not isinstance(limit, bool) else 50))
        with self._lock:
            out = []
            for item in reversed(self._items):
                if cat and item.get("category") != cat:
                    continue
                if not include_done and item.get("done"):
                    continue
                if needle:
                    hay = " ".join([
                        str(item.get("key") or ""),
                        str(item.get("content") or ""),
                        " ".join(item.get("tags") or []),
                        str(item.get("category") or ""),
                    ]).lower()
                    if needle not in hay:
                        continue
                out.append(dict(item))
                if len(out) >= cap:
                    break
            return out

    def save_item(
        self,
        *,
        content: str | None = None,
        category: str | None = None,
        key: str | None = None,
        tags: list[str] | None = None,
        due_at: str | None = None,
        done: bool | None = None,
        item_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        now = _utc_now()
        clean_key = _clean_key(key)
        clean_cat = _clean_category(category) if category is not None else None
        clean_content = str(content).strip()[:1000] if content is not None else None

        with self._lock:
            existing = None
            if item_id:
                existing = next((it for it in self._items if it["id"] == item_id), None)
                if existing is None:
                    raise KeyError(f"Memory item not found: {item_id}")
            elif clean_key:
                target_cat = clean_cat or "preference"
                existing = next(
                    (it for it in self._items if it.get("category") == target_cat and it.get("key") == clean_key),
                    None,
                )

            if existing is not None:
                if clean_content is not None:
                    if not clean_content:
                        raise ValueError("Memory content cannot be empty.")
                    existing["content"] = clean_content
                if clean_cat is not None:
                    existing["category"] = clean_cat
                if key is not None:
                    existing["key"] = clean_key
                if tags is not None:
                    existing["tags"] = _clean_tags(tags)
                if due_at is not None:
                    existing["due_at"] = str(due_at).strip()[:64] or None
                if done is not None:
                    existing["done"] = bool(done)
                existing["updated_at"] = now
                self._persist_unlocked()
                return dict(existing), False

            if not clean_content:
                raise ValueError("Memory content is required.")
            if len(self._items) >= MAX_MEMORY_ITEMS:
                raise ValueError(f"Memory limit ({MAX_MEMORY_ITEMS} items) reached; delete outdated items first.")

            record: dict[str, Any] = {
                "id": "mem_" + uuid.uuid4().hex[:10],
                "category": clean_cat or "preference",
                "key": clean_key,
                "content": clean_content,
                "tags": _clean_tags(tags) if tags is not None else [],
                "due_at": str(due_at).strip()[:64] if due_at else None,
                "done": bool(done) if done is not None else False,
                "created_at": now,
                "updated_at": now,
            }
            self._items.append(record)
            self._persist_unlocked()
            return dict(record), True

    def delete_item(
        self,
        *,
        item_id: str | None = None,
        category: str | None = None,
        key: str | None = None,
    ) -> dict[str, Any]:
        clean_key = _clean_key(key)
        clean_cat = _clean_category(category) if category else None
        with self._lock:
            idx = None
            if item_id:
                idx = next((i for i, it in enumerate(self._items) if it["id"] == item_id), None)
            elif clean_key:
                idx = next(
                    (
                        i
                        for i, it in enumerate(self._items)
                        if it.get("key") == clean_key and (clean_cat is None or it.get("category") == clean_cat)
                    ),
                    None,
                )
            if idx is None:
                raise KeyError("Matching memory item not found.")
            removed = self._items.pop(idx)
            self._persist_unlocked()
            return dict(removed)

    def format_summary(self, max_chars: int = MAX_SUMMARY_CHARS) -> str:
        if max_chars == MAX_SUMMARY_CHARS:
            cached = self._summary_cache
            if cached is not None:
                return cached
        items = self.list_items(include_done=False, limit=40)
        if not items:
            if max_chars == MAX_SUMMARY_CHARS:
                self._summary_cache = ""
            return ""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            grouped.setdefault(item.get("category", "other"), []).append(item)
        order = ("preference", "taste", "reminder", "project", "fact", "other")
        lines: list[str] = []
        used = 0
        for cat in order:
            bucket = grouped.get(cat)
            if not bucket:
                continue
            header = f"[{cat}s]"
            lines.append(header)
            used += len(header) + 1
            for it in bucket:
                prefix = f"{it['key']}: " if it.get("key") else ""
                due = f" (due {it['due_at']})" if it.get("due_at") else ""
                entry = f"- ({it['id']}) {prefix}{it['content']}{due}"
                if used + len(entry) + 1 > max_chars:
                    summary = "\n".join(lines)
                    if max_chars == MAX_SUMMARY_CHARS:
                        self._summary_cache = summary
                    return summary
                lines.append(entry)
                used += len(entry) + 1
        summary = "\n".join(lines)
        if max_chars == MAX_SUMMARY_CHARS:
            self._summary_cache = summary
        return summary

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "memory_list":
            items = self.list_items(
                category=args.get("category"),
                query=args.get("query"),
                include_done=bool(args.get("include_done", False)),
                limit=args.get("limit", 50),
            )
            return {"items": items, "count": len(items), "summary": self.format_summary()}
        if name == "memory_save":
            item, created = self.save_item(
                item_id=args.get("id"),
                content=args.get("content"),
                category=args.get("category"),
                key=args.get("key"),
                tags=args.get("tags"),
                due_at=args.get("due_at"),
                done=args.get("done"),
            )
            return {
                "ok": True,
                "action": "created" if created else "updated",
                "item": item,
                "summary": self.format_summary(),
            }
        if name == "memory_delete":
            removed = self.delete_item(
                item_id=args.get("id"),
                category=args.get("category"),
                key=args.get("key"),
            )
            return {"ok": True, "deleted": removed, "summary": self.format_summary()}
        raise ValueError(f"Unknown memory tool: {name}")
