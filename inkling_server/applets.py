"""Inline applet DOM inspection and interaction tool definitions for Inkling Studio."""

from __future__ import annotations

from typing import Any

APPLET_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "applet_list",
            "description": "List the live inline web applets/charts currently mounted in this chat thread, with their applet_id and label.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_inspect",
            "description": "Inspect the live DOM of an inline applet in this chat thread: returns its visible text, numbered interactive elements (a1, a2, ...) with values/states, and saved inklingState.",
            "parameters": {
                "type": "object",
                "properties": {
                    "applet_id": {
                        "type": "string",
                        "description": "Target applet_id from applet_list. Omit to inspect the most recent mounted applet in this thread.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_act",
            "description": "Interact with the live DOM of an inline applet in this chat thread (click a button, fill an input, select an option, or run a short JS expression inside the sandboxed applet) and return the updated DOM snapshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["click", "fill", "select", "eval"],
                        "description": "DOM action to perform inside the applet.",
                    },
                    "applet_id": {
                        "type": "string",
                        "description": "Target applet_id from applet_list. Omit to act on the most recent mounted applet in this thread.",
                    },
                    "ref": {
                        "type": "string",
                        "description": "Element ref from applet_inspect (e.g. 'a1', 'a2') for click/fill/select.",
                    },
                    "selector": {
                        "type": "string",
                        "description": "Optional CSS selector (e.g. '#reset-btn', 'input[name=hp]') if ref is not provided.",
                    },
                    "value": {
                        "type": "string",
                        "description": "Value to set for fill/select (for checkboxes, 'true' or 'false').",
                    },
                    "expression": {
                        "type": "string",
                        "description": "JavaScript expression to evaluate inside the sandboxed applet when action is 'eval'.",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_preset_source",
            "description": "Fetch the full HTML+CSS+JS source code and default_config of a prebuilt everyday applet preset so you can inspect or customize it on the fly before emitting a modified ```applet block.",
            "parameters": {
                "type": "object",
                "properties": {
                    "preset_id": {
                        "type": "string",
                        "enum": [
                            "timer",
                            "pomodoro",
                            "todo",
                            "calculator",
                            "unit_converter",
                            "world_clock",
                            "habit_tracker",
                            "expense_splitter",
                            "budget_tracker",
                            "scratchpad",
                            "decision_wheel",
                        ],
                        "description": "ID of the prebuilt applet preset to retrieve.",
                    },
                },
                "required": ["preset_id"],
            },
        },
    },
]
