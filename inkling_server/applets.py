"""Inline applet presets & programmable action bridge tool definitions for Inkling Studio."""

from __future__ import annotations

from typing import Any

from .applet_actions import AppletActionStore
from .applet_presets import APPLET_PRESETS, get_applet_preset, list_applet_presets

PRESET_IDS: list[str] = [p["id"] for p in APPLET_PRESETS]

APPLET_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "applet_presets_list",
            "description": "List all prebuilt interactive applet & control widget presets (calculators, timers, stopwatches, sliders, toggles, button pads, color pickers, thermostats, media remotes, status monitors, composite control panels, etc.) with their config keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Optional category filter (e.g. 'controls', 'time', 'math', 'productivity', 'finance', 'lifestyle').",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_preset_source",
            "description": "Fetch the full HTML+CSS+JS source code and default_config of a prebuilt applet preset so you can inspect or customize it before emitting a modified ```applet block.",
            "parameters": {
                "type": "object",
                "properties": {
                    "preset_id": {
                        "type": "string",
                        "description": "ID of the prebuilt applet preset to retrieve (e.g. 'slider', 'toggle', 'button_pad', 'control_panel', 'stopwatch', 'timer', 'calculator', 'color_picker', 'thermostat', 'media_remote', 'status_monitor').",
                    },
                },
                "required": ["preset_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_action_register",
            "description": (
                "Register Python or HTTP backend API code that live chat widgets (sliders, toggles, buttons, color pickers, "
                "thermostats, media remotes, monitors) call via window.inklingAction(name, payload) to control Windows/local "
                "machine APIs (volume, media keys, psutil, ctypes, Wake-on-LAN) or LAN/smart-home devices (Home Assistant, WLED, Hue, Shelly)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Stable action identifier (e.g. 'windows_volume_set', 'windows_volume_get', 'living_room_light_toggle').",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["python", "http"],
                        "description": "'python' for local machine APIs or custom Python networking, or 'http' for declarative REST calls.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Short human-readable description of what this action controls.",
                    },
                    "code": {
                        "type": "string",
                        "description": "For kind='python': Python code defining `def run(payload): return {...}` (or assigning `result = {...}`). Receives the applet's payload dict. Built-in helpers available via `from inkling_server.applet_actions import win_get_volume, win_set_volume, win_media_key, send_wake_on_lan`.",
                    },
                    "url": {
                        "type": "string",
                        "description": "For kind='http': target http(s) URL (supports {key} placeholders from payload, e.g. http://192.168.1.50/json/state).",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                        "description": "For kind='http': HTTP method (default POST).",
                    },
                    "headers": {
                        "type": "object",
                        "description": "For kind='http': optional HTTP headers dict (supports {key} placeholders).",
                    },
                    "body_template": {
                        "description": "For kind='http': optional JSON object/array or string body template supporting {value}/{key} placeholders from payload.",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "description": "Execution timeout in seconds (0.5 to 15, default 8).",
                    },
                },
                "required": ["name", "kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_action_run",
            "description": "Test or invoke a registered applet action immediately with a JSON payload and inspect its returned result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the registered applet action to execute.",
                    },
                    "payload": {
                        "type": "object",
                        "description": "JSON payload passed to the action (e.g. {'value': 50} or {'on': true}).",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_action_list",
            "description": "List all currently registered applet backend actions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_code": {
                        "type": "boolean",
                        "description": "Set true to include full Python source code for each action.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "applet_action_delete",
            "description": "Delete a registered applet backend action by name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the action to delete.",
                    },
                },
                "required": ["name"],
            },
        },
    },
]


def call_applet_tool(action_store: AppletActionStore, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments or {}
    if name == "applet_presets_list":
        cat = str(args.get("category") or "").strip().lower()
        presets = list_applet_presets(include_html=False)
        if cat:
            presets = [p for p in presets if str(p.get("category", "")).lower() == cat]
        return {"ok": True, "count": len(presets), "presets": presets}

    if name == "applet_preset_source":
        preset_id = str(args.get("preset_id") or args.get("preset") or "").strip()
        if not preset_id:
            raise ValueError("Missing required argument `preset_id`.")
        return {"ok": True, "preset": get_applet_preset(preset_id)}

    if name == "applet_action_register":
        saved = action_store.register_action(
            name=str(args.get("name") or ""),
            kind=str(args.get("kind") or ""),
            description=str(args.get("description") or ""),
            code=args.get("code"),
            url=args.get("url"),
            method=str(args.get("method") or "POST"),
            headers=args.get("headers"),
            body_template=args.get("body_template"),
            timeout_seconds=float(args.get("timeout_seconds") or 8.0),
        )
        return {"ok": True, "action": saved}

    if name == "applet_action_run":
        action_name = str(args.get("name") or "").strip()
        payload = args.get("payload") if isinstance(args.get("payload"), dict) else {}
        return action_store.run_action(action_name, payload)

    if name == "applet_action_list":
        items = action_store.list_actions(include_code=bool(args.get("include_code", False)))
        return {"ok": True, "count": len(items), "actions": items}

    if name == "applet_action_delete":
        action_name = str(args.get("name") or "").strip()
        removed = action_store.delete_action(action_name)
        return {"ok": True, "deleted": True, "action": removed}

    raise KeyError(f"Unknown applet tool '{name}'.")
