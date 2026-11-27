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
            "description": "Schedule a timed notification/ping that fires after delay_seconds with an in-app toast, chime, and desktop notification. Returns current_time_iso and fire_at_iso.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short notification title (for example '1-Minute Timer').",
                    },
                    "message": {
                        "type": "string",
                        "description": "Reminder message shown when the timer fires.",
                    },
                    "delay_seconds": {
                        "type": "number",
                        "description": "Seconds from now until the notification fires (1 to 86400).",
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
]
