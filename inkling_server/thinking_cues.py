"""Async JEV (KnowLine System-1) thinking voice-line selector for Inkling Studio.

Classifies the user's prompt asynchronously using KnowLine into a JEV thought
type (12 categories) and conversational tone (5 styles), then selects from 5
hand-crafted, TTS-friendly voice-line variations per JEV type (60 unique lines)
with anti-repeat rotation and probability-weighted variety.

Falls back cleanly (<1 ms) to lightweight structural heuristics whenever
KnowLine is unloaded, warming, or unavailable so speech never stalls.
"""

from __future__ import annotations

import logging
import random
import re
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

JEV_THOUGHT_CRITERIA: dict[str, str] = {
    "casual_direct": (
        "Greeting, friendly banter, quick conversational check-in, or simple direct reply needing no tools."
    ),
    "question_explain": (
        "Asking for an explanation, factual answer, concept breakdown, comparison, or how/why insight."
    ),
    "math_calculate": (
        "Arithmetic, equations, financial/mortgage/budget math, statistics, unit conversion, or numerical calculation."
    ),
    "web_search": (
        "Looking up live or current facts, news, weather, prices, documentation, links, or browsing websites."
    ),
    "code_technical": (
        "Writing, debugging, reviewing, optimizing, or designing code, algorithms, kernels, or technical systems."
    ),
    "files_workspace": (
        "Listing, searching, reading, or inspecting local files, folders, logs, or repository contents."
    ),
    "notes_memory": (
        "Saving, checking, or updating personal journal entries, durable user memories/preferences, or notepad notes."
    ),
    "schedule_plan": (
        "Setting reminders, timers, alarms, schedules, alerts, or organizing tasks and action plans."
    ),
    "creative_brainstorm": (
        "Brainstorming ideas, creative writing, naming, storytelling, design concepts, or open-ended ideation."
    ),
    "applet_control": (
        "Creating interactive widgets, charts, dashboards, or controlling local machine APIs, smart-home devices, or voice."
    ),
    "complex_multi": (
        "Complex multi-step, multi-part, or cross-domain request combining several tasks or deep analysis."
    ),
    "personal_support": (
        "Personal reflection, venting, feelings, stress, frustration, fatigue, or seeking warm empathetic support."
    ),
}

CUE_TONE_CRITERIA: dict[str, str] = {
    "warm": "Friendly, warm, approachable everyday conversation.",
    "focused": "Precise, analytical, technical, or detail-oriented task.",
    "calm": "Steady, gentle, unhurried, reflective, or emotionally sensitive moment.",
    "brisk": "Quick, direct, action-oriented, or time-sensitive command.",
    "expressive": "Curiosity-driven, enthusiastic, creative, or playful inquiry.",
}

TONE_ORDER: tuple[str, ...] = ("warm", "focused", "calm", "brisk", "expressive")

# Five crisp, TTS-friendly variations per JEV thought type (12 x 5 = 60 lines).
# Keyed by tone so KnowLine's cue_tone distribution weights the natural phrasing
# while anti-repeat rotation keeps consecutive thoughts fresh.
THINKING_CUE_BANK: dict[str, dict[str, str]] = {
    "casual_direct": {
        "warm": "Sure thing, let me think for a second.",
        "focused": "Give me just a quick moment on that.",
        "calm": "Let me gather a quick thought for you.",
        "brisk": "Got it, just a second.",
        "expressive": "Oh nice, give me half a second.",
    },
    "question_explain": {
        "warm": "Good question, give me just a moment.",
        "focused": "Let me put together a clear answer for you.",
        "calm": "Interesting question, let me think that through.",
        "brisk": "One second, let me break that down.",
        "expressive": "Ooh, great question, let me unpack that real quick.",
    },
    "math_calculate": {
        "warm": "Sure, let me crunch those numbers real quick.",
        "focused": "Give me a second to run the math on that.",
        "calm": "Let me work out the exact numbers for you.",
        "brisk": "Running the calculation right now.",
        "expressive": "Let me punch those numbers in so we get it exact.",
    },
    "web_search": {
        "warm": "Sure thing, let me look that up for you.",
        "focused": "Give me a moment to check the latest info.",
        "calm": "Let me pull up what's current on that.",
        "brisk": "Checking online for that right now.",
        "expressive": "Hold on, let me go grab the freshest details on that.",
    },
    "code_technical": {
        "warm": "Let me trace through that logic for a second.",
        "focused": "Give me a moment to work through the code.",
        "calm": "Let me think through the cleanest way to build that.",
        "brisk": "On it, let me inspect how that fits together.",
        "expressive": "Nice technical puzzle, let me map out the pieces.",
    },
    "files_workspace": {
        "warm": "Sure, let me take a quick look at those files.",
        "focused": "Give me a second to inspect the workspace.",
        "calm": "Let me check through the folder for you.",
        "brisk": "Pulling up the file details right now.",
        "expressive": "Hold on, let me peek into what's in there.",
    },
    "notes_memory": {
        "warm": "Sure thing, let me check your notes real quick.",
        "focused": "Give me a moment to pull that up.",
        "calm": "Got it, let me take care of that note for you.",
        "brisk": "Handling your notes right now.",
        "expressive": "Let me look through what we've got saved.",
    },
    "schedule_plan": {
        "warm": "Sure, let me get that lined up for you.",
        "focused": "Give me a second to organize the timing on that.",
        "calm": "Let me get your schedule sorted out.",
        "brisk": "Setting that up right now.",
        "expressive": "Alright, let me map out the plan real quick.",
    },
    "creative_brainstorm": {
        "warm": "Fun one, let me brainstorm for a second.",
        "focused": "Give me a moment to sketch out a few ideas.",
        "calm": "Let me let that simmer for just a second.",
        "brisk": "Spinning up a few fresh angles right now.",
        "expressive": "Ooh, love that prompt, let me come up with something good.",
    },
    "applet_control": {
        "warm": "Sure thing, let me wire that up for you.",
        "focused": "Give me a second to put that control together.",
        "calm": "Let me get that panel ready for you.",
        "brisk": "Building that right now.",
        "expressive": "Hold on, let me hook that up cleanly for you.",
    },
    "complex_multi": {
        "warm": "That's a meaty one, give me just a moment.",
        "focused": "Let me map out each part so nothing gets missed.",
        "calm": "Let me take a second to think through all the pieces.",
        "brisk": "Got all of that, working through the steps now.",
        "expressive": "Big multi-part ask, I like it, give me a second.",
    },
    "personal_support": {
        "warm": "I hear you, give me just a moment to think.",
        "focused": "Let me take a second to give you a thoughtful answer.",
        "calm": "Take a breath, let me sit with that for a second.",
        "brisk": "Got you, give me just a quick moment.",
        "expressive": "Thanks for sharing that, let me gather my thoughts.",
    },
}

# Lightweight regex patterns for instant heuristic fallback when KnowLine is unloaded.
_HEURISTIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal_support", re.compile(r"\b(?:vent|stressed|overwhelmed|anxious|tired|burned\s+out|frustrated|sad|lonely|feeling|rough\s+day|hard\s+day)\b", re.IGNORECASE)),
    ("math_calculate", re.compile(r"\b(?:calculate|compute|math|equation|mortgage|interest|percent|percentage|sum|average|median|convert|divide|multiply|solve|\d+\s*[\+\-\*\/\^]\s*\d+)\b|\$\d|\d+%", re.IGNORECASE)),
    ("web_search", re.compile(r"\b(?:search|look\s+up|google|latest|news|weather|price|stock|current\s+(?:price|news|weather|events)|online|website|browse|url|http)\b", re.IGNORECASE)),
    ("applet_control", re.compile(r"\b(?:slider|toggle|widget|applet|dashboard|control\s+panel|volume|dimmer|wled|hue|thermostat|voice|speak\s+faster|switch\s+voice|chart)\b", re.IGNORECASE)),
    ("schedule_plan", re.compile(r"\b(?:remind|reminder|timer|alarm|schedule|calendar|plan|todo|checklist|minutes?|hours?)\b", re.IGNORECASE)),
    ("files_workspace", re.compile(r"\b(?:file|folder|directory|repo|workspace|disk|path|read\s+the\s+file|find\s+files|log\s+file)\b", re.IGNORECASE)),
    ("notes_memory", re.compile(r"\b(?:note|notepad|journal|diary|remember|memory|preference|save\s+this|saved\s+notes)\b", re.IGNORECASE)),
    ("code_technical", re.compile(r"```|\b(?:code|python|golang|go|rust|cuda|triton|bug|debug|refactor|function|class|api|endpoint|compile|kernel|sql|regex|script)\b", re.IGNORECASE)),
    ("creative_brainstorm", re.compile(r"\b(?:brainstorm|story|poem|creative|ideas?|invent|design|imagine|name\s+for|slogan|write\s+a)\b", re.IGNORECASE)),
    ("question_explain", re.compile(r"\?|\b(?:what|why|how|explain|describe|compare|difference\s+between|tell\s+me\s+about)\b", re.IGNORECASE)),
)

_WS_RE = re.compile(r"\s+")
_MULTI_STEP_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+\S|\b(?:and\s+then|after\s+that|also\s+set|plus\s+)\b", re.IGNORECASE)


@dataclass(slots=True)
class ThinkingCueResult:
    text: str
    jev_type: str
    tone: str
    variation_index: int
    variations_count: int
    source: str  # "knowline" | "fallback"
    inference_ms: float = 0.0
    jev_prob: float = 0.0
    tone_prob: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "text": self.text,
            "jev_type": self.jev_type,
            "tone": self.tone,
            "variation_index": self.variation_index,
            "variations_count": self.variations_count,
            "source": self.source,
            "inference_ms": round(self.inference_ms, 2),
            "jev_prob": round(self.jev_prob, 4),
            "tone_prob": round(self.tone_prob, 4),
        }


def classify_jev_type_heuristic(prompt: str) -> tuple[str, str]:
    """Fast zero-latency heuristic classification when KnowLine is not loaded."""
    clean = _WS_RE.sub(" ", (prompt or "").strip())
    if not clean:
        return "casual_direct", "warm"
    words = clean.split()
    hits: list[str] = []
    for jev_type, pat in _HEURISTIC_PATTERNS:
        if pat.search(clean):
            hits.append(jev_type)
    if (len(words) >= 35 and len(hits) >= 2) or (len(hits) >= 3) or (_MULTI_STEP_RE.search(clean) and len(hits) >= 2):
        return "complex_multi", "focused"
    if hits:
        chosen = hits[0]
        tone = "calm" if chosen == "personal_support" else (
            "focused" if chosen in ("math_calculate", "code_technical", "files_workspace") else (
                "expressive" if chosen == "creative_brainstorm" else (
                    "brisk" if chosen in ("schedule_plan", "web_search", "applet_control") else "warm"
                )
            )
        )
        return chosen, tone
    return ("question_explain", "warm") if len(words) > 6 else ("casual_direct", "warm")


class ThinkingCueSelector:
    """Async JEV-backed thinking voice-line selector with anti-repeat memory."""

    def __init__(self, *, history_size: int = 12) -> None:
        self._lock = threading.Lock()
        self._recent: deque[str] = deque(maxlen=max(4, int(history_size)))

    def recent_lines(self) -> list[str]:
        with self._lock:
            return list(self._recent)

    def _remember(self, line: str) -> None:
        with self._lock:
            self._recent.append(line)

    def _choose_variation(
        self,
        jev_type: str,
        tone_probs: dict[str, float],
        *,
        extra_recent: list[str] | None = None,
        rng: random.Random | None = None,
    ) -> tuple[str, str, int, float]:
        bank = THINKING_CUE_BANK.get(jev_type) or THINKING_CUE_BANK["casual_direct"]
        with self._lock:
            avoid = set(self._recent)
        if extra_recent:
            avoid.update(str(x).strip() for x in extra_recent if x)

        # Rank all 5 tones for this JEV type by KnowLine probability (or uniform fallback).
        ranked: list[tuple[str, str, int, float]] = []
        for idx, tone in enumerate(TONE_ORDER):
            line = bank[tone]
            prob = max(0.01, float(tone_probs.get(tone, 0.2)))
            ranked.append((tone, line, idx, prob))
        ranked.sort(key=lambda item: item[3], reverse=True)

        # Prefer variations not spoken recently; if all 5 were recent, allow the oldest ones.
        fresh = [item for item in ranked if item[1] not in avoid]
        pool = fresh if fresh else ranked

        # Weighted sample across the top-3 fresh variations (tempered slightly for natural variety).
        top_pool = pool[: min(3, len(pool))]
        weights = [item[3] ** 0.75 for item in top_pool]
        total_w = sum(weights)
        picker = rng or random
        if total_w <= 0:
            chosen = picker.choice(top_pool)
        else:
            r = picker.random() * total_w
            acc = 0.0
            chosen = top_pool[-1]
            for item, w in zip(top_pool, weights):
                acc += w
                if r <= acc:
                    chosen = item
                    break

        tone, line, idx, prob = chosen
        self._remember(line)
        return tone, line, idx, prob

    async def pick(
        self,
        decision_service: Any,
        prompt: str,
        *,
        history: list[str] | None = None,
        dialog_mode: bool = False,
        recent_lines: list[str] | None = None,
        rng: random.Random | None = None,
    ) -> ThinkingCueResult:
        """Select a thinking voice line asynchronously via KnowLine when loaded, else heuristic fallback."""
        clean_prompt = _WS_RE.sub(" ", (prompt or "").strip())
        if len(clean_prompt) > 1000:
            clean_prompt = clean_prompt[:999].rstrip() + "…"

        state_parts: list[str] = []
        if history:
            for item in history[-3:]:
                snippet = _WS_RE.sub(" ", str(item or "").strip())
                if snippet:
                    state_parts.append(snippet[:240])
        state_parts.append(f"Latest user message: {clean_prompt or 'Hello'}")
        if dialog_mode:
            state_parts.append("Mode: spoken conversational voice dialog.")
        state = "\n".join(state_parts)

        jev_type: str | None = None
        jev_prob = 0.0
        tone_probs: dict[str, float] = {}
        inference_ms = 0.0
        source = "fallback"

        if (
            clean_prompt
            and decision_service is not None
            and callable(getattr(decision_service, "is_loaded", None))
            and decision_service.is_loaded()
        ):
            payload = {
                "state": state,
                "questions": {
                    "jev_type": {
                        "type": "choice",
                        "instructions": (
                            "Classify the primary kind of thinking or work the assistant is about to do "
                            "for the user's latest message."
                        ),
                        "criteria": JEV_THOUGHT_CRITERIA,
                    },
                    "cue_tone": {
                        "type": "choice",
                        "instructions": (
                            "Pick the best conversational tone for a brief spoken thinking acknowledgment "
                            "matching the user's mood and request style."
                        ),
                        "criteria": CUE_TONE_CRITERIA,
                    },
                },
            }
            try:
                decide_fn = getattr(decision_service, "decide_validated", None) or decision_service.decide
                res = await decide_fn(payload)
                answers = res.get("answers") if isinstance(res, dict) else None
                if isinstance(answers, dict):
                    jt_ans = answers.get("jev_type") or {}
                    jt_choice = str(jt_ans.get("choice") or "")
                    jt_probs = jt_ans.get("probabilities") if isinstance(jt_ans.get("probabilities"), dict) else {}
                    if jt_choice in THINKING_CUE_BANK:
                        jev_type = jt_choice
                        jev_prob = float(jt_probs.get(jt_choice, 1.0))
                    elif jt_probs:
                        best_k = max(jt_probs, key=lambda k: float(jt_probs[k]))
                        if best_k in THINKING_CUE_BANK:
                            jev_type = best_k
                            jev_prob = float(jt_probs[best_k])

                    ct_ans = answers.get("cue_tone") or {}
                    ct_probs = ct_ans.get("probabilities") if isinstance(ct_ans.get("probabilities"), dict) else {}
                    if ct_probs:
                        tone_probs = {k: float(v) for k, v in ct_probs.items() if k in TONE_ORDER}
                    elif isinstance(ct_ans.get("choice"), str) and ct_ans["choice"] in TONE_ORDER:
                        tone_probs = {ct_ans["choice"]: 0.75}

                    if jev_type is not None:
                        source = "knowline"
                        inference_ms = float(res.get("inference_ms") or 0.0)
            except Exception as exc:
                logger.debug("KnowLine thinking-cue selection fell back to heuristic: %s", type(exc).__name__, exc_info=True)

        if jev_type is None:
            jev_type, default_tone = classify_jev_type_heuristic(clean_prompt)
            jev_prob = 1.0
            tone_probs = {t: (0.45 if t == default_tone else 0.14) for t in TONE_ORDER}
            source = "fallback"

        tone, line, idx, tone_prob = self._choose_variation(
            jev_type,
            tone_probs,
            extra_recent=recent_lines,
            rng=rng,
        )
        return ThinkingCueResult(
            text=line,
            jev_type=jev_type,
            tone=tone,
            variation_index=idx,
            variations_count=len(THINKING_CUE_BANK[jev_type]),
            source=source,
            inference_ms=inference_ms,
            jev_prob=jev_prob,
            tone_prob=tone_prob,
        )
