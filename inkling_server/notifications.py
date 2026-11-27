"""Notification and timer reminder tool definitions for Inkling Studio."""

from __future__ import annotations

from typing import Any

NOTIFY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "notify_send",
            "description": "Send an immediate in-app toast notification with an optional gentle chime and desktop browser notification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short notification heading (for example 'Heads up' or 'Done').",
                    },
                    "message": {
                        "type": "string",
                        "description": "Notification body text shown to the user.",
                    },
                    "sound": {
                        "type": "boolean",
                        "description": "Play a gentle chime sound (default true).",
                    },
                },
                "required": ["title", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_schedule",
            "description": (
                "Schedule a timed reminder bound to the current thread. When it fires after delay_seconds, "
                "it plays an optional chime, shows a toast and desktop notification, AND posts a contextual "
                "reminder prompt into the originating thread so you can read it with full thread history and "
                "respond contextually (add details, adjust amounts/intervals, push back, or note if already completed). "
                "Returns id, current_time_iso, and fire_at_iso."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short reminder title (for example 'Stretch Break' or 'Oven Check').",
                    },
                    "message": {
                        "type": "string",
                        "description": "Reminder message shown to the user and delivered to the thread when it fires.",
                    },
                    "delay_seconds": {
                        "type": "number",
                        "description": "Seconds from now until the reminder fires (1 to 86400).",
                    },
                    "context": {
                        "type": "string",
                        "description": "Optional extra context or state to carry forward when the reminder fires (e.g. target count, dosage, step, or condition to check).",
                    },
                    "sound": {
                        "type": "boolean",
                        "description": "Play a gentle chime sound when it fires (default true).",
                    },
                },
                "required": ["title", "message", "delay_seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_list",
            "description": "List pending (unfired) scheduled reminders in the current thread (or across all threads) with their ids, remaining_seconds, fire_at_iso, and context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "all_threads": {
                        "type": "boolean",
                        "description": "If true, list pending reminders across all threads instead of only the current thread (default false).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_update",
            "description": (
                "Modify a pending scheduled reminder before it fires: push it back or pull it closer via "
                "adjust_seconds (+/- seconds) or delay_seconds, or update its title, message, context, or sound "
                "(e.g. to reflect increases, decreases, or updated instructions)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Reminder id returned by notify_schedule or notify_list (optional if only one pending reminder exists in this thread).",
                    },
                    "adjust_seconds": {
                        "type": "number",
                        "description": "Relative seconds to shift the fire time (positive pushes back/increases wait; negative pulls closer/decreases wait).",
                    },
                    "delay_seconds": {
                        "type": "number",
                        "description": "Set a new absolute delay in seconds from now (1 to 86400). Overrides adjust_seconds if both are given.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Updated short reminder title.",
                    },
                    "message": {
                        "type": "string",
                        "description": "Updated reminder message body.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Updated contextual notes (e.g. revised count, target, or status).",
                    },
                    "sound": {
                        "type": "boolean",
                        "description": "Whether to play a chime when it fires.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_cancel",
            "description": "Cancel one pending scheduled reminder by id, or cancel all pending reminders in the current thread (e.g. when the user cancels or has already completed the task).",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Reminder id to cancel (optional if only one pending reminder exists in this thread or all=true).",
                    },
                    "all": {
                        "type": "boolean",
                        "description": "Cancel all pending reminders in the current thread (default false).",
                    },
                },
            },
        },
    },
]
