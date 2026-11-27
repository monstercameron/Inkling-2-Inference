"""Scalable async prompt-stats tracker & trend store backed by SQLite WAL + KnowLine System 1.

Scores user prompts asynchronously ONLY while the main LLM is idle (zero added
TTFT/decode latency), persists compact numeric metadata + O(1) incremental
daily/hourly rollups in SQLite, and exposes `stats_trends` for retrieving
chart-ready trend series, distributions, deltas, and time-of-day rhythms.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

VALID_MOODS = ("positive", "calm", "neutral", "stressed", "frustrated", "tired")
VALID_INTENTS = (
    "question_learning",
    "building_coding",
    "planning_organizing",
    "creative_brainstorming",
    "personal_reflection",
    "quick_task",
    "casual_chat",
)

MOOD_CRITERIA = {
    "positive": "Upbeat, enthusiastic, happy, grateful, or encouraged tone.",
    "calm": "Composed, steady, thoughtful, relaxed, or reflective tone.",
    "neutral": "Matter-of-fact, plain, informational, or emotionally neutral tone.",
    "stressed": "Pressured, anxious, worried, overwhelmed, or time-crunched tone.",
    "frustrated": "Annoyed, impatient, stuck, irritated, or exasperated tone.",
    "tired": "Low-energy, fatigued, drained, sleepy, or burned-out tone.",
}

INTENT_CRITERIA = {
    "question_learning": "Asking for explanations, facts, research, or learning a concept.",
    "building_coding": "Writing, debugging, optimizing, or designing software or technical systems.",
    "planning_organizing": "Scheduling, reminders, tasks, lists, workflows, or organizing life/work.",
    "creative_brainstorming": "Writing, ideating, designing, or exploring creative concepts.",
    "personal_reflection": "Sharing feelings, personal thoughts, journaling, or life check-ins.",
    "quick_task": "Short direct command, lookup, conversion, or utility request.",
    "casual_chat": "Greeting, banter, check-in, or open-ended friendly conversation.",
}

VALENCE_SCALE = [
    "very negative emotional tone",
    "slightly negative emotional tone",
    "neutral emotional tone",
    "positive emotional tone",
    "very positive emotional tone",
]
URGENCY_SCALE = [
    "relaxed with no time pressure",
    "low urgency / whenever convenient",
    "moderate urgency / soon",
    "high urgency / immediate or time-critical",
]
CURIOSITY_SCALE = [
    "routine or purely transactional command",
    "mild curiosity",
    "actively curious / asking how or why",
    "deeply exploratory / inquisitive / diving deep",
]
ENERGY_SCALE = [
    "low energy or fatigued",
    "steady and calm energy",
    "engaged and active energy",
    "high energy or excited",
]
COGNITIVE_LOAD_SCALE = [
    "light / simple request",
    "moderate mental effort",
    "complex / multi-part technical or analytical load",
    "heavy / dense / overloaded",
]

STATS_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "stats_trends",
            "description": (
                "Retrieve aggregated user prompt stats and trends over time—including mood distribution, "
                "valence, urgency, curiosity, energy, cognitive load, intent mix, period-over-period deltas, "
                "time-series buckets, and hour-of-day rhythm profiles. Returns chart-ready data for visual trends."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window": {
                        "type": "string",
                        "enum": ["24h", "7d", "30d", "90d", "all"],
                        "description": "Lookback window (default '7d').",
                    },
                    "granularity": {
                        "type": "string",
                        "enum": ["recent", "hourly", "daily", "weekly"],
                        "description": "Time-series bucket granularity: 'recent' (per-prompt), 'hourly', 'daily' (default), or 'weekly'.",
                    },
                    "metrics": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["valence", "urgency", "curiosity", "energy", "cognitive_load", "mood", "intent", "activity"],
                        },
                        "description": "Optional subset of metrics to focus on (omit for all).",
                    },
                    "include_hour_of_day": {
                        "type": "boolean",
                        "description": "Include 24-hour rhythm breakdown showing peak curiosity/urgency/mood hours (default true).",
                    },
                    "recent_limit": {
                        "type": "integer",
                        "description": "Number of recent prompts when granularity='recent' (1-50, default 15).",
                    },
                },
            },
        },
    },
]


@dataclass(slots=True)
class PromptSample:
    text: str
    ts_unix: float
    local_date: str
    local_hour: int
    weekday: str
    word_count: int
    char_count: int
    has_question: bool
    has_code: bool
    tool_top: str | None = None


def build_stats_questions() -> dict[str, dict[str, Any]]:
    """Build KnowLine multi-question payload for prompt metadata scoring."""
    return {
        "mood": {
            "type": "choice",
            "instructions": "Classify the user's primary emotional mood in this prompt.",
            "criteria": MOOD_CRITERIA,
        },
        "valence": {
            "type": "score",
            "instructions": "Rate the overall emotional valence (positivity vs negativity) of this prompt.",
            "criteria": VALENCE_SCALE,
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate the user's urgency or time pressure in this prompt.",
            "criteria": URGENCY_SCALE,
        },
        "curiosity": {
            "type": "score",
            "instructions": "Rate the user's level of curiosity or exploratory interest in this prompt.",
            "criteria": CURIOSITY_SCALE,
        },
        "energy": {
            "type": "score",
            "instructions": "Rate the user's apparent energy level in this prompt.",
            "criteria": ENERGY_SCALE,
        },
        "cognitive_load": {
            "type": "score",
            "instructions": "Rate the cognitive complexity or mental load of what the user is tackling.",
            "criteria": COGNITIVE_LOAD_SCALE,
        },
        "intent": {
            "type": "choice",
            "instructions": "Classify the user's primary intent in this prompt.",
            "criteria": INTENT_CRITERIA,
        },
    }


def _norm_ordinal(answer: dict[str, Any] | None, levels: int, default: float = 50.0) -> float:
    if not isinstance(answer, dict):
        return default
    raw = answer.get("score")
    if not isinstance(raw, (int, float)) or not math.isfinite(raw) or levels <= 1:
        return default
    pct = max(0.0, min(100.0, (float(raw) / float(levels - 1)) * 100.0))
    return round(pct, 1)


def parse_knowline_stats(answers: dict[str, Any]) -> dict[str, Any]:
    """Convert raw KnowLine multi-question answers into normalized 0..100 metadata."""
    mood_ans = answers.get("mood") or {}
    mood = str(mood_ans.get("choice") or "neutral")
    if mood not in VALID_MOODS:
        mood = "neutral"

    intent_ans = answers.get("intent") or {}
    intent = str(intent_ans.get("choice") or "casual_chat")
    if intent not in VALID_INTENTS:
        intent = "casual_chat"

    return {
        "mood": mood,
        "intent": intent,
        "valence": _norm_ordinal(answers.get("valence"), len(VALENCE_SCALE), 50.0),
        "urgency": _norm_ordinal(answers.get("urgency"), len(URGENCY_SCALE), 25.0),
        "curiosity": _norm_ordinal(answers.get("curiosity"), len(CURIOSITY_SCALE), 40.0),
        "energy": _norm_ordinal(answers.get("energy"), len(ENERGY_SCALE), 50.0),
        "cognitive_load": _norm_ordinal(answers.get("cognitive_load"), len(COGNITIVE_LOAD_SCALE), 35.0),
    }


def extract_prompt_sample(
    messages: list[dict[str, Any]],
    *,
    tool_top: str | None = None,
    now: datetime | None = None,
) -> PromptSample | None:
    """Extract a trackable user PromptSample from a chat request, skipping system/tool/reminder turns."""
    if not messages:
        return None
    last = messages[-1]
    if last.get("role") != "user":
        return None

    content = last.get("content")
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        parts = [
            str(p.get("text") or "").strip()
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        text = " ".join(p for p in parts if p).strip()
    else:
        text = ""

    if not text or len(text) < 2:
        return None
    # Skip synthetic scheduled reminder prompts and internal title-generation prompts.
    if text.startswith("[Scheduled Reminder Fired]"):
        return None
    for msg in messages:
        if msg.get("role") == "system":
            sc = str(msg.get("content") or "")
            if "Generate a concise 3-5 word conversation title" in sc:
                return None

    dt = now or datetime.now().astimezone()
    words = text.split()
    return PromptSample(
        text=text[:1500],
        ts_unix=dt.timestamp(),
        local_date=dt.strftime("%Y-%m-%d"),
        local_hour=dt.hour,
        weekday=dt.strftime("%a"),
        word_count=len(words),
        char_count=len(text),
        has_question="?" in text,
        has_code=("```" in text) or any(tok in text for tok in ("def ", "func ", "class ", "SELECT ", "import ")),
        tool_top=tool_top,
    )


class PromptStatsStore:
    """Scalable SQLite WAL store with O(1) incremental rollups + automatic raw retention compaction."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        raw_retention_days: int = 90,
        max_raw_events: int = 50000,
    ) -> None:
        self.path = path or (Path(__file__).resolve().parent.parent / "stats.db")
        self.raw_retention_days = max(1, int(raw_retention_days))
        self.max_raw_events = max(100, int(max_raw_events))
        self._lock = threading.Lock()
        self._writes_since_prune = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA temp_store=MEMORY;

                CREATE TABLE IF NOT EXISTS prompt_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_unix REAL NOT NULL,
                    ts_iso TEXT NOT NULL,
                    local_date TEXT NOT NULL,
                    local_hour INTEGER NOT NULL,
                    weekday TEXT NOT NULL,
                    mood TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    valence REAL NOT NULL,
                    urgency REAL NOT NULL,
                    curiosity REAL NOT NULL,
                    energy REAL NOT NULL,
                    cognitive_load REAL NOT NULL,
                    word_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    has_question INTEGER NOT NULL,
                    has_code INTEGER NOT NULL,
                    tool_top TEXT,
                    source TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_prompt_events_ts ON prompt_events(ts_unix DESC);
                CREATE INDEX IF NOT EXISTS idx_prompt_events_date ON prompt_events(local_date);

                CREATE TABLE IF NOT EXISTS daily_rollups (
                    local_date TEXT PRIMARY KEY,
                    count INTEGER NOT NULL DEFAULT 0,
                    sum_valence REAL NOT NULL DEFAULT 0,
                    sum_urgency REAL NOT NULL DEFAULT 0,
                    sum_curiosity REAL NOT NULL DEFAULT 0,
                    sum_energy REAL NOT NULL DEFAULT 0,
                    sum_cognitive_load REAL NOT NULL DEFAULT 0,
                    sum_words INTEGER NOT NULL DEFAULT 0,
                    question_count INTEGER NOT NULL DEFAULT 0,
                    code_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS hourly_rollups (
                    local_hour INTEGER PRIMARY KEY,
                    count INTEGER NOT NULL DEFAULT 0,
                    sum_valence REAL NOT NULL DEFAULT 0,
                    sum_urgency REAL NOT NULL DEFAULT 0,
                    sum_curiosity REAL NOT NULL DEFAULT 0,
                    sum_energy REAL NOT NULL DEFAULT 0,
                    sum_cognitive_load REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS bucket_label_counts (
                    bucket_type TEXT NOT NULL,
                    bucket_key TEXT NOT NULL,
                    dim TEXT NOT NULL,
                    label TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (bucket_type, bucket_key, dim, label)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def total_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(count), 0) AS n FROM daily_rollups").fetchone()
            return int(row["n"]) if row else 0

    def record_event(
        self,
        sample: PromptSample,
        metrics: dict[str, Any],
        *,
        source: str = "knowline",
    ) -> dict[str, Any]:
        ts_iso = datetime.fromtimestamp(sample.ts_unix, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        mood = str(metrics.get("mood") or "neutral")
        intent = str(metrics.get("intent") or "casual_chat")
        valence = float(metrics.get("valence", 50.0))
        urgency = float(metrics.get("urgency", 25.0))
        curiosity = float(metrics.get("curiosity", 40.0))
        energy = float(metrics.get("energy", 50.0))
        cognitive_load = float(metrics.get("cognitive_load", 35.0))

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO prompt_events (
                    ts_unix, ts_iso, local_date, local_hour, weekday,
                    mood, intent, valence, urgency, curiosity, energy, cognitive_load,
                    word_count, char_count, has_question, has_code, tool_top, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample.ts_unix,
                    ts_iso,
                    sample.local_date,
                    sample.local_hour,
                    sample.weekday,
                    mood,
                    intent,
                    valence,
                    urgency,
                    curiosity,
                    energy,
                    cognitive_load,
                    sample.word_count,
                    sample.char_count,
                    1 if sample.has_question else 0,
                    1 if sample.has_code else 0,
                    sample.tool_top,
                    source,
                ),
            )
            event_id = cur.lastrowid

            cur.execute(
                """
                INSERT INTO daily_rollups (
                    local_date, count, sum_valence, sum_urgency, sum_curiosity,
                    sum_energy, sum_cognitive_load, sum_words, question_count, code_count
                ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(local_date) DO UPDATE SET
                    count = count + 1,
                    sum_valence = sum_valence + excluded.sum_valence,
                    sum_urgency = sum_urgency + excluded.sum_urgency,
                    sum_curiosity = sum_curiosity + excluded.sum_curiosity,
                    sum_energy = sum_energy + excluded.sum_energy,
                    sum_cognitive_load = sum_cognitive_load + excluded.sum_cognitive_load,
                    sum_words = sum_words + excluded.sum_words,
                    question_count = question_count + excluded.question_count,
                    code_count = code_count + excluded.code_count
                """,
                (
                    sample.local_date,
                    valence,
                    urgency,
                    curiosity,
                    energy,
                    cognitive_load,
                    sample.word_count,
                    1 if sample.has_question else 0,
                    1 if sample.has_code else 0,
                ),
            )

            cur.execute(
                """
                INSERT INTO hourly_rollups (
                    local_hour, count, sum_valence, sum_urgency, sum_curiosity, sum_energy, sum_cognitive_load
                ) VALUES (?, 1, ?, ?, ?, ?, ?)
                ON CONFLICT(local_hour) DO UPDATE SET
                    count = count + 1,
                    sum_valence = sum_valence + excluded.sum_valence,
                    sum_urgency = sum_urgency + excluded.sum_urgency,
                    sum_curiosity = sum_curiosity + excluded.sum_curiosity,
                    sum_energy = sum_energy + excluded.sum_energy,
                    sum_cognitive_load = sum_cognitive_load + excluded.sum_cognitive_load
                """,
                (sample.local_hour, valence, urgency, curiosity, energy, cognitive_load),
            )

            label_rows = [
                ("day", sample.local_date, "mood", mood),
                ("day", sample.local_date, "intent", intent),
                ("all", "global", "mood", mood),
                ("all", "global", "intent", intent),
            ]
            if sample.tool_top:
                label_rows.append(("day", sample.local_date, "tool", sample.tool_top))
                label_rows.append(("all", "global", "tool", sample.tool_top))

            cur.executemany(
                """
                INSERT INTO bucket_label_counts (bucket_type, bucket_key, dim, label, count)
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(bucket_type, bucket_key, dim, label) DO UPDATE SET count = count + 1
                """,
                label_rows,
            )

            self._writes_since_prune += 1
            if self._writes_since_prune >= 200:
                self._writes_since_prune = 0
                self._prune_raw_unlocked(cur, now_unix=sample.ts_unix)

            self._conn.commit()
            return {
                "id": event_id,
                "ts_iso": ts_iso,
                "local_date": sample.local_date,
                "mood": mood,
                "intent": intent,
                "valence": valence,
                "urgency": urgency,
                "curiosity": curiosity,
                "energy": energy,
                "cognitive_load": cognitive_load,
                "source": source,
            }

    def _prune_raw_unlocked(self, cur: sqlite3.Cursor, *, now_unix: float) -> None:
        cutoff = now_unix - (self.raw_retention_days * 86400.0)
        cur.execute("DELETE FROM prompt_events WHERE ts_unix < ?", (cutoff,))
        row = cur.execute("SELECT COUNT(*) AS n FROM prompt_events").fetchone()
        if row and int(row["n"]) > self.max_raw_events:
            excess = int(row["n"]) - self.max_raw_events
            cur.execute(
                "DELETE FROM prompt_events WHERE id IN (SELECT id FROM prompt_events ORDER BY ts_unix ASC LIMIT ?)",
                (excess,),
            )

    def clear(self) -> int:
        with self._lock:
            prev = self._conn.execute("SELECT COALESCE(SUM(count), 0) AS n FROM daily_rollups").fetchone()
            n = int(prev["n"]) if prev else 0
            self._conn.executescript(
                """
                DELETE FROM prompt_events;
                DELETE FROM daily_rollups;
                DELETE FROM hourly_rollups;
                DELETE FROM bucket_label_counts;
                """
            )
            self._conn.commit()
            return n

    def _window_cutoff(self, window: str, now_dt: datetime) -> tuple[float | None, str | None]:
        days_map = {"24h": 1, "7d": 7, "30d": 30, "90d": 90}
        if window == "all" or window not in days_map:
            return None, None
        days = days_map[window]
        start_dt = now_dt - timedelta(days=days)
        return start_dt.timestamp(), start_dt.strftime("%Y-%m-%d")

    def query_trends(
        self,
        *,
        window: str = "7d",
        granularity: str = "daily",
        metrics: list[str] | None = None,
        include_hour_of_day: bool = True,
        recent_limit: int = 15,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        win = window if window in ("24h", "7d", "30d", "90d", "all") else "7d"
        gran = granularity if granularity in ("recent", "hourly", "daily", "weekly") else "daily"
        rec_cap = max(1, min(50, int(recent_limit) if isinstance(recent_limit, int) and not isinstance(recent_limit, bool) else 15))
        now_dt = now or datetime.now().astimezone()
        start_unix, start_date = self._window_cutoff(win, now_dt)

        with self._lock:
            # 1. Pull daily rollup rows within window (O(days), scalable to millions of prompts).
            if start_date is not None:
                daily_rows = self._conn.execute(
                    "SELECT * FROM daily_rollups WHERE local_date >= ? ORDER BY local_date ASC",
                    (start_date,),
                ).fetchall()
                label_rows = self._conn.execute(
                    "SELECT bucket_key, dim, label, count FROM bucket_label_counts WHERE bucket_type = 'day' AND bucket_key >= ?",
                    (start_date,),
                ).fetchall()
            else:
                daily_rows = self._conn.execute("SELECT * FROM daily_rollups ORDER BY local_date ASC").fetchall()
                label_rows = self._conn.execute(
                    "SELECT bucket_key, dim, label, count FROM bucket_label_counts WHERE bucket_type = 'day'"
                ).fetchall()

            day_labels: dict[str, dict[str, dict[str, int]]] = {}
            mood_dist: dict[str, int] = {}
            intent_dist: dict[str, int] = {}
            tool_dist: dict[str, int] = {}
            for r in label_rows:
                bk, dim, lbl, cnt = r["bucket_key"], r["dim"], r["label"], int(r["count"])
                day_labels.setdefault(bk, {}).setdefault(dim, {})[lbl] = cnt
                if dim == "mood":
                    mood_dist[lbl] = mood_dist.get(lbl, 0) + cnt
                elif dim == "intent":
                    intent_dist[lbl] = intent_dist.get(lbl, 0) + cnt
                elif dim == "tool":
                    tool_dist[lbl] = tool_dist.get(lbl, 0) + cnt

            # 2. Build time series according to requested granularity.
            series: list[dict[str, Any]] = []
            if gran == "recent":
                if start_unix is not None:
                    ev_rows = self._conn.execute(
                        "SELECT * FROM prompt_events WHERE ts_unix >= ? ORDER BY ts_unix DESC LIMIT ?",
                        (start_unix, rec_cap),
                    ).fetchall()
                else:
                    ev_rows = self._conn.execute(
                        "SELECT * FROM prompt_events ORDER BY ts_unix DESC LIMIT ?",
                        (rec_cap,),
                    ).fetchall()
                for idx, ev in enumerate(reversed(ev_rows), 1):
                    series.append(
                        {
                            "bucket": f"#{idx} ({ev['local_date']} {int(ev['local_hour']):02d}:00)",
                            "ts_iso": ev["ts_iso"],
                            "count": 1,
                            "valence": round(float(ev["valence"]), 1),
                            "urgency": round(float(ev["urgency"]), 1),
                            "curiosity": round(float(ev["curiosity"]), 1),
                            "energy": round(float(ev["energy"]), 1),
                            "cognitive_load": round(float(ev["cognitive_load"]), 1),
                            "top_mood": ev["mood"],
                            "top_intent": ev["intent"],
                        }
                    )
            elif gran == "hourly":
                cutoff = start_unix if start_unix is not None else (now_dt - timedelta(days=7)).timestamp()
                hr_rows = self._conn.execute(
                    """
                    SELECT local_date, local_hour, COUNT(*) AS count,
                           AVG(valence) AS valence, AVG(urgency) AS urgency,
                           AVG(curiosity) AS curiosity, AVG(energy) AS energy,
                           AVG(cognitive_load) AS cognitive_load
                    FROM prompt_events
                    WHERE ts_unix >= ?
                    GROUP BY local_date, local_hour
                    ORDER BY local_date ASC, local_hour ASC
                    """,
                    (cutoff,),
                ).fetchall()
                for r in hr_rows:
                    series.append(
                        {
                            "bucket": f"{r['local_date']} {int(r['local_hour']):02d}:00",
                            "count": int(r["count"]),
                            "valence": round(float(r["valence"]), 1),
                            "urgency": round(float(r["urgency"]), 1),
                            "curiosity": round(float(r["curiosity"]), 1),
                            "energy": round(float(r["energy"]), 1),
                            "cognitive_load": round(float(r["cognitive_load"]), 1),
                        }
                    )
            elif gran == "weekly":
                weeks: dict[str, dict[str, Any]] = {}
                for r in daily_rows:
                    d = datetime.strptime(r["local_date"], "%Y-%m-%d")
                    iso_y, iso_w, _ = d.isocalendar()
                    wk = f"{iso_y}-W{iso_w:02d}"
                    acc = weeks.setdefault(
                        wk,
                        {"count": 0, "v": 0.0, "u": 0.0, "c": 0.0, "e": 0.0, "cl": 0.0, "moods": {}, "intents": {}},
                    )
                    acc["count"] += int(r["count"])
                    acc["v"] += float(r["sum_valence"])
                    acc["u"] += float(r["sum_urgency"])
                    acc["c"] += float(r["sum_curiosity"])
                    acc["e"] += float(r["sum_energy"])
                    acc["cl"] += float(r["sum_cognitive_load"])
                    dl = day_labels.get(r["local_date"], {})
                    for lbl, cnt in dl.get("mood", {}).items():
                        acc["moods"][lbl] = acc["moods"].get(lbl, 0) + cnt
                    for lbl, cnt in dl.get("intent", {}).items():
                        acc["intents"][lbl] = acc["intents"].get(lbl, 0) + cnt
                for wk in sorted(weeks.keys()):
                    acc = weeks[wk]
                    n = max(1, acc["count"])
                    series.append(
                        {
                            "bucket": wk,
                            "count": acc["count"],
                            "valence": round(acc["v"] / n, 1),
                            "urgency": round(acc["u"] / n, 1),
                            "curiosity": round(acc["c"] / n, 1),
                            "energy": round(acc["e"] / n, 1),
                            "cognitive_load": round(acc["cl"] / n, 1),
                            "top_mood": max(acc["moods"].items(), key=lambda kv: kv[1])[0] if acc["moods"] else None,
                            "top_intent": max(acc["intents"].items(), key=lambda kv: kv[1])[0] if acc["intents"] else None,
                        }
                    )
            else:  # daily
                for r in daily_rows:
                    n = max(1, int(r["count"]))
                    dl = day_labels.get(r["local_date"], {})
                    moods = dl.get("mood", {})
                    intents = dl.get("intent", {})
                    series.append(
                        {
                            "bucket": r["local_date"],
                            "count": int(r["count"]),
                            "valence": round(float(r["sum_valence"]) / n, 1),
                            "urgency": round(float(r["sum_urgency"]) / n, 1),
                            "curiosity": round(float(r["sum_curiosity"]) / n, 1),
                            "energy": round(float(r["sum_energy"]) / n, 1),
                            "cognitive_load": round(float(r["sum_cognitive_load"]) / n, 1),
                            "avg_words": round(float(r["sum_words"]) / n, 1),
                            "top_mood": max(moods.items(), key=lambda kv: kv[1])[0] if moods else None,
                            "top_intent": max(intents.items(), key=lambda kv: kv[1])[0] if intents else None,
                        }
                    )

            # 3. Overall summary + period-over-period deltas (second half vs first half of series).
            total_prompts = sum(int(r["count"]) for r in daily_rows)
            if total_prompts > 0:
                avg_valence = round(sum(float(r["sum_valence"]) for r in daily_rows) / total_prompts, 1)
                avg_urgency = round(sum(float(r["sum_urgency"]) for r in daily_rows) / total_prompts, 1)
                avg_curiosity = round(sum(float(r["sum_curiosity"]) for r in daily_rows) / total_prompts, 1)
                avg_energy = round(sum(float(r["sum_energy"]) for r in daily_rows) / total_prompts, 1)
                avg_load = round(sum(float(r["sum_cognitive_load"]) for r in daily_rows) / total_prompts, 1)
                avg_words = round(sum(int(r["sum_words"]) for r in daily_rows) / total_prompts, 1)
            else:
                avg_valence = avg_urgency = avg_curiosity = avg_energy = avg_load = avg_words = 0.0

            deltas: dict[str, float] = {}
            if len(series) >= 2:
                mid = len(series) // 2
                first, second = series[:mid], series[mid:]
                for key in ("valence", "urgency", "curiosity", "energy", "cognitive_load"):
                    w1 = sum(p["count"] for p in first) or 1
                    w2 = sum(p["count"] for p in second) or 1
                    a1 = sum(p[key] * p["count"] for p in first) / w1
                    a2 = sum(p[key] * p["count"] for p in second) / w2
                    deltas[key + "_delta"] = round(a2 - a1, 1)

            # 4. Hour-of-day circadian rhythm profile (at most 24 rows, O(1)).
            hour_profile: list[dict[str, Any]] = []
            peak_curiosity_hour: int | None = None
            peak_urgency_hour: int | None = None
            if include_hour_of_day:
                h_rows = self._conn.execute("SELECT * FROM hourly_rollups ORDER BY local_hour ASC").fetchall()
                for r in h_rows:
                    n = max(1, int(r["count"]))
                    hour_profile.append(
                        {
                            "hour": int(r["local_hour"]),
                            "label": f"{int(r['local_hour']):02d}:00",
                            "count": int(r["count"]),
                            "valence": round(float(r["sum_valence"]) / n, 1),
                            "urgency": round(float(r["sum_urgency"]) / n, 1),
                            "curiosity": round(float(r["sum_curiosity"]) / n, 1),
                            "energy": round(float(r["sum_energy"]) / n, 1),
                            "cognitive_load": round(float(r["sum_cognitive_load"]) / n, 1),
                        }
                    )
                if hour_profile:
                    peak_curiosity_hour = max(hour_profile, key=lambda x: (x["curiosity"], x["count"]))["hour"]
                    peak_urgency_hour = max(hour_profile, key=lambda x: (x["urgency"], x["count"]))["hour"]

            summary: dict[str, Any] = {
                "total_prompts": total_prompts,
                "window": win,
                "granularity": gran,
                "scale": "0-100",
                "averages": {
                    "valence": avg_valence,
                    "urgency": avg_urgency,
                    "curiosity": avg_curiosity,
                    "energy": avg_energy,
                    "cognitive_load": avg_load,
                    "avg_words": avg_words,
                },
                "deltas": deltas,
                "dominant_mood": max(mood_dist.items(), key=lambda kv: kv[1])[0] if mood_dist else None,
                "dominant_intent": max(intent_dist.items(), key=lambda kv: kv[1])[0] if intent_dist else None,
                "peak_curiosity_hour": peak_curiosity_hour,
                "peak_urgency_hour": peak_urgency_hour,
            }

            result: dict[str, Any] = {
                "summary": summary,
                "series": series,
                "mood_distribution": dict(sorted(mood_dist.items(), key=lambda kv: kv[1], reverse=True)),
                "intent_distribution": dict(sorted(intent_dist.items(), key=lambda kv: kv[1], reverse=True)),
                "tool_distribution": dict(sorted(tool_dist.items(), key=lambda kv: kv[1], reverse=True)),
            }
            if include_hour_of_day:
                result["hour_of_day"] = hour_profile
            if metrics:
                result["requested_metrics"] = list(metrics)
            return result


class PromptStatsTracker:
    """Bounded async idle-time worker that scores prompts via KnowLine when the LLM is idle."""

    def __init__(
        self,
        store: PromptStatsStore,
        *,
        decision_service_getter: Callable[[], Any],
        is_llm_busy: Callable[[], bool],
        max_queue: int = 256,
        idle_settle_seconds: float = 0.4,
        busy_poll_seconds: float = 0.25,
    ) -> None:
        self.store = store
        self._get_decision = decision_service_getter
        self._is_llm_busy = is_llm_busy
        self._max_queue = max(8, int(max_queue))
        self._idle_settle = max(0.0, float(idle_settle_seconds))
        self._busy_poll = max(0.02, float(busy_poll_seconds))
        self._queue: asyncio.Queue[PromptSample] | None = None
        self._worker_task: asyncio.Task[Any] | None = None
        self._dropped = 0
        self._processed = 0
        self._last_error: str | None = None

    def status(self) -> dict[str, Any]:
        pending = self._queue.qsize() if self._queue is not None else 0
        return {
            "available": True,
            "tool_count": len(STATS_TOOLS),
            "total_tracked": self.store.total_count(),
            "pending_queue": pending,
            "processed_session": self._processed,
            "dropped": self._dropped,
            "last_error": self._last_error,
        }

    def start(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self._max_queue)
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = loop.create_task(self._worker_loop())

    async def stop(self) -> None:
        task = self._worker_task
        self._worker_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._queue = None

    def enqueue(self, sample: PromptSample | None) -> bool:
        if sample is None:
            return False
        if self._worker_task is None or self._worker_task.done():
            self.start()
        if self._queue is None:
            return False
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(sample)
            return True
        except asyncio.QueueFull:
            self._dropped += 1
            return False

    async def _wait_until_llm_idle(self) -> None:
        while True:
            while self._is_llm_busy():
                await asyncio.sleep(self._busy_poll)
            if self._idle_settle <= 0:
                return
            await asyncio.sleep(self._idle_settle)
            if not self._is_llm_busy():
                return

    async def process_sample(self, sample: PromptSample) -> dict[str, Any]:
        """Score one sample using KnowLine when loaded, or lightweight fallback metadata."""
        decision = self._get_decision()
        metrics: dict[str, Any] | None = None
        source = "basic"

        if decision is not None and callable(getattr(decision, "is_loaded", None)) and decision.is_loaded():
            try:
                payload = {
                    "state": f"User prompt ({sample.local_date} {sample.local_hour:02d}:00, {sample.word_count} words):\n{sample.text}",
                    "questions": build_stats_questions(),
                }
                decide_fn = getattr(decision, "decide_validated", None) or decision.decide
                res = await decide_fn(payload)
                answers = res.get("answers") if isinstance(res, dict) else None
                if isinstance(answers, dict) and answers:
                    metrics = parse_knowline_stats(answers)
                    source = "knowline"
                    self._last_error = None
            except Exception as exc:
                self._last_error = str(exc)
                logger.debug("Prompt stats KnowLine scoring skipped: %s", type(exc).__name__, exc_info=True)

        if metrics is None:
            metrics = {
                "mood": "neutral",
                "intent": "building_coding" if sample.has_code else ("question_learning" if sample.has_question else "casual_chat"),
                "valence": 50.0,
                "urgency": 45.0 if "!" in sample.text else 25.0,
                "curiosity": 65.0 if sample.has_question else 35.0,
                "energy": 50.0,
                "cognitive_load": 60.0 if (sample.has_code or sample.word_count > 40) else 30.0,
            }

        saved = await asyncio.to_thread(self.store.record_event, sample, metrics, source=source)
        self._processed += 1
        return saved

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            sample = await self._queue.get()
            try:
                await self._wait_until_llm_idle()
                await self.process_sample(sample)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("PromptStatsTracker worker error: %s", type(exc).__name__, exc_info=True)
            finally:
                self._queue.task_done()

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "stats_trends":
            data = self.store.query_trends(
                window=str(args.get("window") or "7d"),
                granularity=str(args.get("granularity") or "daily"),
                metrics=args.get("metrics") if isinstance(args.get("metrics"), list) else None,
                include_hour_of_day=bool(args.get("include_hour_of_day", True)),
                recent_limit=args.get("recent_limit", 15),
            )
            data["tracker"] = self.status()
            return data
        raise ValueError(f"Unknown stats tool: {name}")
