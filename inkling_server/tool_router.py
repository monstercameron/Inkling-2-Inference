"""Dynamic, schema-driven System-1 tool routing using the local KnowLine decision model.

Builds candidate criteria directly from the declared OpenAI tool schemas on each
request—no hard-coded tool names or static routing tables—so built-in tools
(memory, journal, notepad, notifications, stats, math, search, filesystem, voice,
applets, browser) and arbitrary external MCP tools are routed uniformly.

Core safety principle ("first, do no harm" for complex prompts):
- Aggressively pruning tools only helps on short, clear, single-intent prompts.
- On complex, multi-step, multi-domain, or open-ended prompts, false-positive
  pruning or biased "top match" steering can derail the main System-2 model.
- Therefore KnowLine evaluates BOTH `prompt_scope` (simple_direct vs single_tool
  vs complex_multi vs unclear_vague) and `tool_route`, combined with lightweight
  structural complexity signals:
  1. direct              — short, clear non-tool prompt (direct_prob >= 0.90,
                           top family < 0.08, not complex) -> [] tools
  2. routed              — clear single-family intent -> winning family + siblings
                           (with NO biased "top match" steering text)
  3. compound            — 2-family prompt with clear scope -> top families expanded
                           (up to 16 tools) + active-turn prefixes preserved
  4. passthrough_complex — complex, multi-step, long, or multi-domain prompt ->
                           full declared toolset unchanged, zero steering bias
  5. ambiguous           — genuinely vague/underspecified prompt -> widened
                           candidates + concise clarification hint
  6. fallback            — KnowLine unloaded/warming/errored -> full toolset
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DIRECT_KEY = "none"
DIRECT_DESCRIPTION = (
    "Answer directly without calling any tool—ONLY when no declared tool applies "
    "(never choose 'none' when a declared tool's description says to always use it, such as math calculations)."
)

SCOPE_CRITERIA: dict[str, str] = {
    "simple_direct": (
        "A short, straightforward conversational question, greeting, explanation, or creative/coding answer "
        "that needs no external tools or actions."
    ),
    "single_tool": (
        "A clear, focused single-intent request that can be fulfilled by one tool or one single tool family "
        "(e.g. one calculation, one note save, one web search, one voice change, or one widget + its single action)."
    ),
    "complex_multi": (
        "A complex, multi-part, multi-step, or cross-domain request asking to do two or more distinct tasks, "
        "combine multiple capabilities (e.g. calculate + save + remind, build a multi-widget dashboard + hook up "
        "devices + schedule alerts, research + analyze + record), or follow detailed multi-clause specifications."
    ),
    "unclear_vague": (
        "A short, genuinely underspecified or ambiguous request missing key intent or target "
        "(e.g. 'save this', 'do it', 'set a timer' without details) where clarification would help."
    ),
}

DEFAULT_DIRECT_THRESHOLD = 0.90
DEFAULT_MIN_TOOL_PROB = 0.06
DEFAULT_FAMILY_ACTIVE_THRESHOLD = 0.08
DEFAULT_COMPOUND_SECONDARY_THRESHOLD = 0.07
DEFAULT_COMPLEX_SCOPE_THRESHOLD = 0.32
DEFAULT_VAGUE_SCOPE_THRESHOLD = 0.45
DEFAULT_AMBIGUOUS_TIE_MARGIN = 0.18
DEFAULT_AMBIGUOUS_TIE_FLOOR = 0.18
DEFAULT_HIGH_ENTROPY_THRESHOLD = 0.72
DEFAULT_EXTREME_ENTROPY_THRESHOLD = 0.85
DEFAULT_CUMULATIVE_TARGET = 0.90
DEFAULT_MAX_TOOLS = 7
DEFAULT_MAX_SIBLING_CAP = 14
DEFAULT_MAX_COMPOUND_TOOLS = 18
DEFAULT_MAX_COMPOUND_FAMILIES = 3
MAX_CRITERIA = 255
MAX_DESC_CHARS = 260

_WS_RE = re.compile(r"\s+")
_MULTI_STEP_LIST_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)
_STEP_CONNECTOR_RE = re.compile(
    r"\b(?:and\s+then|then\s+(?:also\s+)?|after\s+that|also\s+(?:set|add|save|show|check|switch|create|make|send|build|search|calculate|link|wire)|plus\s+|finally\s*,?)\b",
    re.IGNORECASE,
)
_CLAUSE_ACTION_RE = re.compile(
    r"\b(?:calculate|compute|solve|search|look\s+up|find|save|add|log|record|remind|timer|alarm|switch|change|set|build|create|make|link|wire|control|toggle|slider|monitor|check|show|list|read|open|browse|play|pause|mute)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ToolRouteDecision:
    mode: str  # "direct" | "routed" | "compound" | "passthrough_complex" | "ambiguous" | "fallback"
    selected_tools: list[dict[str, Any]]
    selected_names: list[str]
    top_tool: str | None = None
    top_prob: float = 0.0
    direct_prob: float = 0.0
    entropy: float = 0.0
    selected_families: list[str] = field(default_factory=list)
    scope: str | None = None
    complex_prob: float = 0.0
    inference_ms: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "scope": self.scope,
            "selected": list(self.selected_names),
            "families": list(self.selected_families),
            "top_tool": self.top_tool,
            "top_prob": round(self.top_prob, 4),
            "direct_prob": round(self.direct_prob, 4),
            "complex_prob": round(self.complex_prob, 4),
            "entropy": round(self.entropy, 4),
            "inference_ms": round(self.inference_ms, 2),
        }


def _compact_description(name: str, raw_desc: str | None) -> str:
    text = _WS_RE.sub(" ", str(raw_desc or "").strip())
    if not text:
        return f"Call the {name} tool."
    if len(text) <= MAX_DESC_CHARS:
        return text
    dot = text.find(". ")
    if 48 <= dot <= MAX_DESC_CHARS - 1:
        # Include a second sentence if it also fits comfortably.
        dot2 = text.find(". ", dot + 2)
        if dot2 != -1 and dot2 <= MAX_DESC_CHARS - 1:
            return text[: dot2 + 1]
        return text[: dot + 1]
    return text[: MAX_DESC_CHARS - 1].rstrip(" ,;:-") + "…"


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item["text"]).strip())
                elif item.get("type") == "image_url":
                    parts.append("[attached image]")
        return " ".join(p for p in parts if p)
    return ""


def _latest_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _extract_text_content(msg.get("content"))
    return ""


def _tool_prefix(name: str) -> str | None:
    if "_" in name:
        prefix = name.split("_", 1)[0].strip()
        if prefix:
            return prefix + "_"
    if "." in name:
        prefix = name.split(".", 1)[0].strip()
        if prefix:
            return prefix + "."
    return None


def _family_key(name: str) -> str:
    return _tool_prefix(name) or name


def _normalized_entropy(values: list[float]) -> float:
    positive = [v for v in values if v > 0.0]
    if len(positive) <= 1:
        return 0.0
    total = sum(positive)
    if total <= 0.0:
        return 0.0
    h = -sum((v / total) * math.log(v / total) for v in positive)
    return max(0.0, min(1.0, h / math.log(len(positive))))


def assess_prompt_complexity(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Fast, domain-agnostic structural check for complex/multi-step prompts.

    This never picks specific tools; it only detects whether a prompt is
    structurally complex (multi-clause, itemized steps, long specification,
    code/data payload, or mid-turn multi-tool workflow) so the router avoids
    harmful tool pruning or false "ambiguous" interruptions.
    """
    raw = _latest_user_text(messages)
    compact = _WS_RE.sub(" ", raw).strip()
    char_len = len(compact)
    word_count = len(compact.split()) if compact else 0

    list_items = len(_MULTI_STEP_LIST_RE.findall(raw))
    has_code_block = "```" in raw
    step_connectors = len(_STEP_CONNECTOR_RE.findall(compact))

    # Split into rough clauses on commas/semicolons/" and "/" then " and count distinct action verbs.
    clauses = [c.strip() for c in re.split(r"[;\n]|,\s+(?:and\s+|then\s+)?|\s+and\s+|\s+then\s+", compact) if c.strip()]
    distinct_action_clauses = 0
    seen_verbs: set[str] = set()
    for clause in clauses:
        matches = [m.group(0).lower() for m in _CLAUSE_ACTION_RE.finditer(clause)]
        if matches:
            verb = matches[0]
            if verb not in seen_verbs:
                seen_verbs.add(verb)
                distinct_action_clauses += 1

    # Check if we are mid-turn with multiple tool families already called in this turn.
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = idx
    turn_tool_calls = 0
    turn_families: set[str] = set()
    for msg in messages[last_user_idx + 1 :] if last_user_idx >= 0 else ():
        if msg.get("role") == "tool":
            turn_tool_calls += 1
            tname = str(msg.get("name") or "").strip()
            if tname:
                turn_families.add(_family_key(tname))

    reasons: list[str] = []
    if list_items >= 2:
        reasons.append("itemized_steps")
    if char_len >= 320 and word_count >= 50:
        reasons.append("long_spec")
    if has_code_block and char_len >= 180:
        reasons.append("code_payload")
    if distinct_action_clauses >= 3:
        reasons.append("multi_action_clauses")
    if step_connectors >= 1 and distinct_action_clauses >= 2 and word_count >= 16:
        reasons.append("chained_steps")
    if len(turn_families) >= 2:
        reasons.append("multi_family_turn")

    return {
        "is_complex": bool(reasons),
        "reasons": reasons,
        "char_len": char_len,
        "word_count": word_count,
        "distinct_action_clauses": distinct_action_clauses,
        "mid_turn_tools": turn_tool_calls,
    }


def build_tool_criteria(
    tools: list[dict[str, Any]],
    *,
    include_direct: bool = True,
) -> dict[str, str]:
    """Derive KnowLine choice criteria directly from declared tool schemas."""
    criteria: dict[str, str] = {}
    if include_direct:
        criteria[DIRECT_KEY] = DIRECT_DESCRIPTION

    max_tools = MAX_CRITERIA - (1 if include_direct else 0)
    for tool in tools[:max_tools]:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name or name == DIRECT_KEY or name in criteria:
            continue
        criteria[name] = _compact_description(name, fn.get("description"))
    return criteria


def build_routing_state(
    messages: list[dict[str, Any]],
    *,
    max_messages: int = 8,
    max_chars: int = 3600,
) -> tuple[str, set[str]]:
    """Build a compact conversation state for KnowLine and collect active-turn tool prefixes.

    Preserves the latest user prompt up to 1600 chars so complex instructions are
    never cut off before KnowLine evaluates them.
    """
    relevant: list[tuple[str, str, bool]] = []
    active_prefixes: set[str] = set()
    browser_context_line: str | None = None

    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = idx

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "system" or role == "developer":
            sys_text = _extract_text_content(msg.get("content"))
            if "shared browser currently has" in sys_text.lower():
                active_prefixes.add("browser_")
                compact_sys = _WS_RE.sub(" ", sys_text).strip()
                if len(compact_sys) > 260:
                    compact_sys = compact_sys[:259].rstrip() + "…"
                browser_context_line = compact_sys
            continue
        if role == "tool":
            tname = str(msg.get("name") or "").strip()
            if idx > last_user_idx and tname:
                if pref := _tool_prefix(tname):
                    active_prefixes.add(pref)
            raw = _WS_RE.sub(" ", _extract_text_content(msg.get("content")))
            if len(raw) > 260:
                raw = raw[:259].rstrip() + "…"
            relevant.append(("Tool result (" + (tname or "tool") + ")", raw or "completed", False))
            continue
        text = _WS_RE.sub(" ", _extract_text_content(msg.get("content")))
        if role == "assistant" and msg.get("tool_calls"):
            called = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    cname = str(fn["name"])
                    called.append(cname)
                    if idx > last_user_idx:
                        if pref := _tool_prefix(cname):
                            active_prefixes.add(pref)
            if called:
                call_note = f"[called {', '.join(called)}]"
                text = f"{text} {call_note}".strip() if text else call_note
        if not text:
            continue
        is_latest_user = idx == last_user_idx
        limit = 1600 if is_latest_user else 420
        if len(text) > limit:
            text = text[: limit - 1].rstrip() + "…"
        label = "User" if role == "user" else "Assistant"
        relevant.append((label, text, is_latest_user))

    tail = relevant[-max_messages:]
    lines: list[str] = []
    used = 0
    for label, text, _ in reversed(tail):
        entry = f"{label}: {text}"
        if lines and used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
    lines.reverse()
    if browser_context_line:
        lines.insert(0, f"Context: {browser_context_line}")
    state = "\n".join(lines) if lines else "User: Hello"
    return state, active_prefixes


def select_tools_from_scores(
    tools: list[dict[str, Any]],
    probabilities: dict[str, float],
    *,
    required: bool = False,
    active_prefixes: set[str] | None = None,
    scope_probs: dict[str, float] | None = None,
    structural_complex: bool = False,
    word_count: int = 0,
    direct_threshold: float = DEFAULT_DIRECT_THRESHOLD,
    min_tool_prob: float = DEFAULT_MIN_TOOL_PROB,
    cumulative_target: float = DEFAULT_CUMULATIVE_TARGET,
    max_tools: int = DEFAULT_MAX_TOOLS,
    max_sibling_cap: int = DEFAULT_MAX_SIBLING_CAP,
    max_compound_tools: int = DEFAULT_MAX_COMPOUND_TOOLS,
) -> ToolRouteDecision:
    """Select active tools using scope gating, family-mass aggregation, and safe complex passthrough."""
    by_name: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            name = str(fn["name"])
            by_name[name] = t
            order.append(name)

    direct_prob = float(probabilities.get(DIRECT_KEY, 0.0))
    ranked = sorted(
        ((name, float(probabilities.get(name, 0.0))) for name in order),
        key=lambda kv: kv[1],
        reverse=True,
    )
    top_tool, top_prob = ranked[0] if ranked else (None, 0.0)

    # Aggregate probability mass structurally by tool family prefix (e.g. math_, journal_, notepad_).
    family_mass: dict[str, float] = {}
    family_members: dict[str, list[str]] = {}
    for name, prob in ranked:
        fam = _family_key(name)
        family_mass[fam] = family_mass.get(fam, 0.0) + prob
        family_members.setdefault(fam, []).append(name)

    ranked_families = sorted(family_mass.items(), key=lambda kv: kv[1], reverse=True)
    top_fam_mass = ranked_families[0][1] if ranked_families else 0.0
    second_fam_mass = ranked_families[1][1] if len(ranked_families) > 1 else 0.0
    third_fam_mass = ranked_families[2][1] if len(ranked_families) > 2 else 0.0
    fam_entropy = _normalized_entropy([m for _, m in ranked_families if m >= 0.01])

    # Scope classification from KnowLine's `prompt_scope` head (optional when unit-tested standalone).
    s_probs = scope_probs or {}
    scope_winner: str | None = max(s_probs, key=lambda k: float(s_probs[k])) if s_probs else None
    complex_prob = float(s_probs.get("complex_multi", 0.0))
    vague_prob = float(s_probs.get("unclear_vague", 0.0))
    simple_direct_prob = float(s_probs.get("simple_direct", 0.0))

    # Tier 1: High-confidence direct answer (NEVER prune to direct if prompt is complex/multi-step
    # or an active tool session such as an open shared browser is in progress).
    has_active_family = bool(active_prefixes and any(p in family_members for p in active_prefixes))
    is_complex_signal = structural_complex or complex_prob >= DEFAULT_COMPLEX_SCOPE_THRESHOLD
    if (
        not required
        and not is_complex_signal
        and not has_active_family
        and direct_prob >= direct_threshold
        and top_prob < min_tool_prob
        and top_fam_mass < DEFAULT_FAMILY_ACTIVE_THRESHOLD
    ):
        return ToolRouteDecision(
            mode="direct",
            selected_tools=[],
            selected_names=[],
            top_tool=top_tool,
            top_prob=top_prob,
            direct_prob=direct_prob,
            entropy=fam_entropy,
            scope=scope_winner or "simple_direct",
            complex_prob=complex_prob,
            scores=dict(probabilities),
        )

    # Also allow clean direct answer for pure explanatory/coding prompts even if slightly long,
    # ONLY when BOTH KnowLine heads strongly agree no tools are needed.
    if (
        not required
        and not has_active_family
        and simple_direct_prob >= 0.70
        and complex_prob < 0.20
        and direct_prob >= 0.92
        and top_prob < min_tool_prob
        and top_fam_mass < DEFAULT_FAMILY_ACTIVE_THRESHOLD
    ):
        return ToolRouteDecision(
            mode="direct",
            selected_tools=[],
            selected_names=[],
            top_tool=top_tool,
            top_prob=top_prob,
            direct_prob=direct_prob,
            entropy=fam_entropy,
            scope=scope_winner or "simple_direct",
            complex_prob=complex_prob,
            scores=dict(probabilities),
        )

    # Compute ambiguity indicators for short/underspecified prompts BEFORE complex fan-out
    # so a brief ambiguous prompt like "save this" (scope=unclear_vague or close tie across
    # journal/notepad/memory) is not mistaken for a multi-step complex specification.
    active_fams = [fam for fam, mass in ranked_families if mass >= DEFAULT_FAMILY_ACTIVE_THRESHOLD]
    is_short_or_unknown = word_count == 0 or word_count <= 14
    is_vague_scope = vague_prob >= DEFAULT_VAGUE_SCOPE_THRESHOLD and is_short_or_unknown and top_fam_mass < 0.65
    is_extreme_entropy = fam_entropy >= DEFAULT_EXTREME_ENTROPY_THRESHOLD and top_fam_mass < 0.40
    is_close_tie = (
        is_short_or_unknown
        and len(ranked_families) >= 2
        and second_fam_mass >= DEFAULT_AMBIGUOUS_TIE_FLOOR
        and (top_fam_mass - second_fam_mass) < DEFAULT_AMBIGUOUS_TIE_MARGIN
        and top_fam_mass < 0.50
    )
    is_uncertain_middle = (
        not required
        and is_short_or_unknown
        and 0.30 <= direct_prob < direct_threshold
        and top_fam_mass < 0.45
        and len(active_fams) >= 2
    )
    is_high_entropy = is_short_or_unknown and fam_entropy >= DEFAULT_HIGH_ENTROPY_THRESHOLD and top_fam_mass < 0.50

    is_short_ambiguous = is_vague_scope or (
        not is_complex_signal and (is_extreme_entropy or is_close_tie or is_uncertain_middle or is_high_entropy)
    )

    # Tier 4 (Complex Passthrough): Never prune tools or falsely flag ambiguity on complex,
    # multi-step, or multi-domain prompts—give the main System-2 model the full declared toolset!
    if is_complex_signal or (
        not is_short_ambiguous
        and (len(active_fams) >= 3 or (third_fam_mass >= 0.06 and second_fam_mass >= 0.09))
    ):
        return ToolRouteDecision(
            mode="passthrough_complex",
            selected_tools=[by_name[n] for n in order],
            selected_names=list(order),
            top_tool=top_tool,
            top_prob=top_prob,
            direct_prob=direct_prob,
            entropy=fam_entropy,
            selected_families=[fam for fam, _ in ranked_families[:4]],
            scope=scope_winner or "complex_multi",
            complex_prob=complex_prob,
            scores=dict(probabilities),
        )

    is_ambiguous = is_short_ambiguous

    # If entropy is high on a longer detailed prompt (not genuinely vague), prefer full toolset
    # passthrough instead of telling the chat model to stop and ask a clarifying question!
    if not is_short_or_unknown and (fam_entropy >= DEFAULT_HIGH_ENTROPY_THRESHOLD or (0.30 <= direct_prob < direct_threshold and len(active_fams) >= 2)):
        return ToolRouteDecision(
            mode="passthrough_complex",
            selected_tools=[by_name[n] for n in order],
            selected_names=list(order),
            top_tool=top_tool,
            top_prob=top_prob,
            direct_prob=direct_prob,
            entropy=fam_entropy,
            selected_families=[fam for fam, _ in ranked_families[:4]],
            scope=scope_winner or "complex_multi",
            complex_prob=complex_prob,
            scores=dict(probabilities),
        )

    is_compound = (
        not is_ambiguous
        and len(ranked_families) >= 2
        and second_fam_mass >= DEFAULT_COMPOUND_SECONDARY_THRESHOLD
    )

    # Extreme entropy on a short/unclear prompt -> pass full toolset unchanged.
    if is_extreme_entropy:
        return ToolRouteDecision(
            mode="ambiguous",
            selected_tools=[by_name[n] for n in order],
            selected_names=list(order),
            top_tool=top_tool,
            top_prob=top_prob,
            direct_prob=direct_prob,
            entropy=fam_entropy,
            selected_families=[fam for fam, _ in ranked_families[:4]],
            scope=scope_winner or "unclear_vague",
            complex_prob=complex_prob,
            scores=dict(probabilities),
        )

    chosen_set: set[str] = set()
    chosen_fams: list[str] = []

    if is_compound or is_ambiguous:
        target_fams: list[str] = []
        for fam, mass in ranked_families:
            if len(target_fams) >= DEFAULT_MAX_COMPOUND_FAMILIES:
                break
            if mass >= min_tool_prob or len(target_fams) < 2:
                target_fams.append(fam)
        for pref in active_prefixes or ():
            if pref not in target_fams and pref in family_members:
                target_fams.append(pref)
        chosen_fams = list(target_fams)
        for fam in target_fams:
            for member in family_members.get(fam, ()):
                if len(chosen_set) >= max_compound_tools:
                    break
                chosen_set.add(member)
        mode = "ambiguous" if is_ambiguous else "compound"
    else:
        # Tier 2: Clear single-family route.
        cum_prob = 0.0
        total_tool_mass = sum(p for _, p in ranked) or 1.0
        for name, prob in ranked:
            if len(chosen_set) >= max_tools:
                break
            if not chosen_set or prob >= min_tool_prob or (cum_prob / total_tool_mass) < cumulative_target:
                chosen_set.add(name)
                cum_prob += prob
            else:
                break

        sibling_prefixes: set[str] = set(active_prefixes or ())
        if top_tool:
            if pref := _tool_prefix(top_tool):
                sibling_prefixes.add(pref)
            chosen_fams.append(_family_key(top_tool))

        if sibling_prefixes:
            for name, _ in ranked:
                if len(chosen_set) >= max_sibling_cap:
                    break
                pref = _tool_prefix(name)
                if pref and pref in sibling_prefixes:
                    chosen_set.add(name)
        mode = "routed"

    selected_names = [n for n in order if n in chosen_set]
    selected_tools = [by_name[n] for n in selected_names]
    return ToolRouteDecision(
        mode=mode,
        selected_tools=selected_tools,
        selected_names=selected_names,
        top_tool=top_tool,
        top_prob=top_prob,
        direct_prob=direct_prob,
        entropy=fam_entropy,
        selected_families=chosen_fams,
        scope=scope_winner,
        complex_prob=complex_prob,
        scores=dict(probabilities),
    )


def format_routing_guidance(decision: ToolRouteDecision) -> str | None:
    """Return minimal, non-biasing guidance only when genuinely helpful.

    Deliberately returns None for `routed`, `direct`, `passthrough_complex`,
    and `fallback` so the System-1 router NEVER nudges the main model toward a
    specific tool name or interrupts a complex request.
    """
    if decision.mode == "compound" and decision.selected_names:
        return (
            "Multi-part request detected: make sure to complete every part of the user's request—"
            "call independent tools in parallel or chain sequential tool steps across rounds until all parts are fulfilled."
        )
    if decision.mode == "ambiguous":
        fams = ", ".join(decision.selected_families) if decision.selected_families else "multiple options"
        return (
            f"The user's short request may be ambiguous across candidate actions ({fams}). "
            "Check conversation history first: if the intended action and parameters are clear from context, proceed; "
            "only if critical intent is genuinely unclear, ask one concise clarifying question instead of guessing."
        )
    return None


async def route_tools_with_decision(
    decision_service: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    required: bool = False,
) -> ToolRouteDecision:
    """Use the resident KnowLine decision model to dynamically route tools without starving complex prompts."""
    if not tools or len(tools) < 2:
        names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
        return ToolRouteDecision(mode="fallback", selected_tools=list(tools), selected_names=names)

    complexity = assess_prompt_complexity(messages)

    # Fast zero-overhead safety gate: if the prompt is structurally multi-step/complex
    # (e.g. itemized steps, >=3 distinct action clauses, long spec, or already spanning
    # multiple tool families mid-turn), pass the full declared toolset straight to the
    # System-2 chat model with zero pruning risk and zero latency!
    if complexity["is_complex"]:
        names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
        return ToolRouteDecision(
            mode="passthrough_complex",
            selected_tools=list(tools),
            selected_names=names,
            scope="complex_multi",
            complex_prob=1.0,
        )

    include_direct = not required
    criteria = build_tool_criteria(tools, include_direct=include_direct)
    if len(criteria) < 2:
        names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
        return ToolRouteDecision(mode="fallback", selected_tools=list(tools), selected_names=names)

    state, active_prefixes = build_routing_state(messages)
    tool_instructions = (
        "Choose the single best next action for the assistant's next step based on the latest user message, "
        "conversation context, and declared tool descriptions. Honor any explicit rule in a tool's description "
        "(e.g., if a declared calculator/math tool says to ALWAYS use it instead of mental math, select it over 'none'). "
        "Pick 'none' only when no declared tool is needed (or a tool result already provides everything needed to reply)."
        if include_direct
        else "Choose the single best tool for the assistant to call next based on the conversation context."
    )
    scope_instructions = (
        "Classify the scope and complexity of the user's latest request in context. "
        "Choose 'complex_multi' whenever the user asks for two or more distinct tasks, chains multiple actions "
        "(even in one sentence), or combines multiple capabilities; choose 'unclear_vague' ONLY for brief, "
        "underspecified requests missing critical target/intent."
    )
    payload = {
        "state": state,
        "questions": {
            "prompt_scope": {
                "type": "choice",
                "instructions": scope_instructions,
                "criteria": SCOPE_CRITERIA,
            },
            "tool_route": {
                "type": "choice",
                "instructions": tool_instructions,
                "criteria": criteria,
            },
        },
    }
    try:
        decide_fn = getattr(decision_service, "decide_validated", None) or decision_service.decide
        res = await decide_fn(payload)
        answers = res.get("answers") or {}
        scope_ans = answers.get("prompt_scope") or {}
        scope_probs = scope_ans.get("probabilities") if isinstance(scope_ans.get("probabilities"), dict) else None
        if not scope_probs and isinstance(scope_ans.get("choice"), str):
            scope_probs = {scope_ans["choice"]: 1.0}

        answer = answers.get("tool_route") or {}
        probs = answer.get("probabilities")
        if not isinstance(probs, dict) or not probs:
            choice = answer.get("choice")
            if isinstance(choice, str) and choice in criteria:
                probs = {choice: 1.0}
            else:
                raise ValueError("Decision model returned no tool probabilities.")
        decision = select_tools_from_scores(
            tools,
            probs,
            required=required,
            active_prefixes=active_prefixes,
            scope_probs=scope_probs,
            structural_complex=complexity["is_complex"],
            word_count=complexity["word_count"],
        )
        decision.inference_ms = float(res.get("inference_ms") or 0.0)
        return decision
    except Exception as exc:
        logger.warning("KnowLine tool routing failed; falling back to full toolset: %s", type(exc).__name__, exc_info=True)
        names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
        return ToolRouteDecision(mode="fallback", selected_tools=list(tools), selected_names=names)
