"""Programmable backend action bridge for Inkling Studio inline applets.

Lets the LLM write and register named Python or HTTP actions that sandboxed
inline chat widgets (sliders, toggles, button pads, color pickers, thermostats,
media remotes, status monitors, custom ```applet apps) invoke safely via
`window.inklingAction(name, payload)`.

Security model:
- Inline applets remain isolated inside `<iframe sandbox="allow-scripts">`
  (no `allow-same-origin`, no raw network/OS access).
- Actions execute on the local Studio server behind private-LAN/loopback CSRF
  origin checks (and authenticated Inkling Remote pairing cookies from mobile).
- Python actions execute in a dedicated subprocess with a strict timeout so a
  misbehaving script can never hang or crash the FastAPI/CUDA server.
- HTTP actions support local LAN/home-automation devices (Home Assistant, WLED,
  Shelly, Hue, Tasmota, Roku, webhooks) while blocking non-HTTP schemes and
  cloud instance metadata endpoints (169.254.169.254).
"""

from __future__ import annotations

import ctypes
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

DEFAULT_ACTIONS_PATH = Path(__file__).resolve().parent.parent / "applet_actions.json"

ACTION_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$")
ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
MAX_CODE_CHARS = 32000
MAX_TIMEOUT_SECONDS = 15.0
DEFAULT_TIMEOUT_SECONDS = 8.0
MAX_ACTIONS = 200
MAX_OUTPUT_CHARS = 32000


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_action_name(name: str) -> str:
    clean = str(name or "").strip()
    if not ACTION_NAME_RE.match(clean):
        raise ValueError(
            "Invalid action name. Use 1-64 characters starting with a letter (letters, digits, '_', '-', '.')."
        )
    return clean


def _validate_http_url(url: str) -> str:
    clean = str(url or "").strip()
    parts = urlsplit(clean)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("HTTP action URL must start with http:// or https:// and include a valid host.")
    host = parts.hostname.strip("[]").lower()
    if host in ("metadata.google.internal", "metadata.goog"):
        raise ValueError("Cloud metadata endpoints are blocked.")
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
        if str(ip) in ("169.254.169.254", "169.254.170.2", "fd00:ec2::254"):
            raise ValueError("Cloud metadata endpoints are blocked.")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
    return clean


# ---------------------------------------------------------------------------
# Built-in zero-dependency Windows local machine helpers (importable by
# model-generated Python actions via `from inkling_server.applet_actions import ...`)
# ---------------------------------------------------------------------------

def _win_endpoint_volume():
    """Return a ctypes pointer to the default Windows Core Audio IAudioEndpointVolume."""
    if sys.platform != "win32":
        raise RuntimeError("Windows Core Audio API is only available on Windows.")

    from ctypes import POINTER, Structure, byref, c_float, c_int, c_uint, c_ulong, c_void_p, c_wchar_p

    class GUID(Structure):
        _fields_ = [
            ("Data1", c_ulong),
            ("Data2", ctypes.c_ushort),
            ("Data3", ctypes.c_ushort),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    def make_guid(s: str) -> GUID:
        g = GUID()
        ole32 = ctypes.windll.ole32
        ole32.CLSIDFromString.argtypes = [c_wchar_p, POINTER(GUID)]
        ole32.CLSIDFromString.restype = ctypes.c_long
        hr = ole32.CLSIDFromString(s, byref(g))
        if hr != 0:
            raise OSError(f"CLSIDFromString failed: 0x{hr & 0xFFFFFFFF:08X}")
        return g

    ole32 = ctypes.windll.ole32
    ole32.CoInitialize(None)
    clsid_mmdev = make_guid("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
    iid_mmdev = make_guid("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    iid_epvol = make_guid("{5CDF2C82-841E-4546-9722-0CF74078229A}")

    ole32.CoCreateInstance.argtypes = [POINTER(GUID), c_void_p, c_uint, POINTER(GUID), POINTER(c_void_p)]
    ole32.CoCreateInstance.restype = ctypes.c_long

    enumerator = c_void_p()
    hr = ole32.CoCreateInstance(byref(clsid_mmdev), None, 23, byref(iid_mmdev), byref(enumerator))
    if hr != 0 or not enumerator.value:
        raise OSError(f"CoCreateInstance(MMDeviceEnumerator) failed: 0x{hr & 0xFFFFFFFF:08X}")

    def com_vtable(ptr_val: int, index: int, restype, *argtypes):
        vtable_ptr = ctypes.cast(ptr_val, POINTER(c_void_p)).contents.value
        fn_addr = ctypes.cast(vtable_ptr + index * ctypes.sizeof(c_void_p), POINTER(c_void_p)).contents.value
        proto = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
        return proto(fn_addr)

    # IMMDeviceEnumerator::GetDefaultAudioEndpoint (vtable slot 4): eRender=0, eMultimedia=1
    get_default = com_vtable(enumerator.value, 4, ctypes.c_long, c_int, c_int, POINTER(c_void_p))
    device = c_void_p()
    hr = get_default(enumerator.value, 0, 1, byref(device))
    release_enum = com_vtable(enumerator.value, 2, c_ulong)
    release_enum(enumerator.value)
    if hr != 0 or not device.value:
        raise OSError(f"GetDefaultAudioEndpoint failed: 0x{hr & 0xFFFFFFFF:08X}")

    # IMMDevice::Activate (vtable slot 3)
    activate = com_vtable(device.value, 3, ctypes.c_long, POINTER(GUID), c_uint, c_void_p, POINTER(c_void_p))
    epvol = c_void_p()
    hr = activate(device.value, byref(iid_epvol), 23, None, byref(epvol))
    release_dev = com_vtable(device.value, 2, c_ulong)
    release_dev(device.value)
    if hr != 0 or not epvol.value:
        raise OSError(f"IMMDevice::Activate(IAudioEndpointVolume) failed: 0x{hr & 0xFFFFFFFF:08X}")

    return epvol, com_vtable


def win_get_volume() -> dict[str, Any]:
    """Read Windows master output volume (0-100) and mute state via Core Audio COM."""
    epvol, com_vtable = _win_endpoint_volume()
    try:
        # IAudioEndpointVolume slots: 9=GetMasterVolumeLevelScalar, 15=GetMute
        get_scalar = com_vtable(epvol.value, 9, ctypes.c_long, ctypes.POINTER(ctypes.c_float))
        get_mute = com_vtable(epvol.value, 15, ctypes.c_long, ctypes.POINTER(ctypes.c_int))
        level = ctypes.c_float()
        muted = ctypes.c_int()
        hr1 = get_scalar(epvol.value, ctypes.byref(level))
        hr2 = get_mute(epvol.value, ctypes.byref(muted))
        if hr1 != 0 or hr2 != 0:
            raise OSError(f"GetMasterVolume/GetMute failed: 0x{hr1 & 0xFFFFFFFF:08X} / 0x{hr2 & 0xFFFFFFFF:08X}")
        pct = round(max(0.0, min(1.0, float(level.value))) * 100)
        return {"value": pct, "volume": pct, "muted": bool(muted.value)}
    finally:
        release = com_vtable(epvol.value, 2, ctypes.c_ulong)
        release(epvol.value)


def win_set_volume(percent: float | None = None, muted: bool | None = None) -> dict[str, Any]:
    """Set Windows master output volume (0-100) and/or mute state via Core Audio COM."""
    epvol, com_vtable = _win_endpoint_volume()
    try:
        # IAudioEndpointVolume slots: 7=SetMasterVolumeLevelScalar, 14=SetMute
        if percent is not None:
            scalar = max(0.0, min(1.0, float(percent) / 100.0))
            set_scalar = com_vtable(epvol.value, 7, ctypes.c_long, ctypes.c_float, ctypes.c_void_p)
            hr = set_scalar(epvol.value, ctypes.c_float(scalar), None)
            if hr != 0:
                raise OSError(f"SetMasterVolumeLevelScalar failed: 0x{hr & 0xFFFFFFFF:08X}")
        if muted is not None:
            set_mute = com_vtable(epvol.value, 14, ctypes.c_long, ctypes.c_int, ctypes.c_void_p)
            hr = set_mute(epvol.value, int(bool(muted)), None)
            if hr != 0:
                raise OSError(f"SetMute failed: 0x{hr & 0xFFFFFFFF:08X}")
    finally:
        release = com_vtable(epvol.value, 2, ctypes.c_ulong)
        release(epvol.value)
    return win_get_volume()


def win_media_key(command: str) -> dict[str, Any]:
    """Send a Windows media transport virtual key (play_pause, next, prev, stop, mute, vol_up, vol_down)."""
    if sys.platform != "win32":
        raise RuntimeError("Windows media keys are only available on Windows.")
    vk_map = {
        "play_pause": 0xB3,
        "play": 0xB3,
        "pause": 0xB3,
        "next": 0xB0,
        "prev": 0xB1,
        "previous": 0xB1,
        "stop": 0xB2,
        "mute": 0xAD,
        "vol_down": 0xAE,
        "vol_up": 0xAF,
    }
    key = str(command or "").strip().lower()
    if key not in vk_map:
        raise ValueError(f"Unknown media command '{command}'. Use one of: {', '.join(sorted(vk_map))}")
    vk = vk_map[key]
    user32 = ctypes.windll.user32
    user32.keybd_event(vk, 0, 0, 0)
    user32.keybd_event(vk, 0, 2, 0)  # KEYEVENTF_KEYUP
    return {"ok": True, "command": key}


def send_wake_on_lan(mac_address: str, broadcast: str = "255.255.255.255", port: int = 9) -> dict[str, Any]:
    """Send a Wake-on-LAN magic UDP packet on the local network."""
    hex_str = re.sub(r"[^0-9a-fA-F]", "", str(mac_address or ""))
    if len(hex_str) != 12:
        raise ValueError("MAC address must contain 12 hex digits (e.g. AA:BB:CC:DD:EE:FF).")
    packet = b"\xff" * 6 + bytes.fromhex(hex_str) * 16
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(packet, (broadcast, int(port)))
    return {"ok": True, "mac": mac_address, "broadcast": broadcast, "port": int(port)}


# ---------------------------------------------------------------------------
# Template substitution for declarative HTTP actions
# ---------------------------------------------------------------------------

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.-]+)\}")


def _lookup_path(payload: dict[str, Any], key: str) -> Any:
    if key in payload:
        return payload[key]
    cur: Any = payload
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _render_template(obj: Any, payload: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        # Exact placeholder match preserves native JSON types (numbers, booleans, dicts)
        m = _PLACEHOLDER_RE.fullmatch(obj)
        if m:
            val = _lookup_path(payload, m.group(1))
            return val if val is not None else obj
        return _PLACEHOLDER_RE.sub(
            lambda match: str(_lookup_path(payload, match.group(1)))
            if _lookup_path(payload, match.group(1)) is not None
            else match.group(0),
            obj,
        )
    if isinstance(obj, list):
        return [_render_template(v, payload) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _render_template(v, payload) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Subprocess Python action runner
# ---------------------------------------------------------------------------

_PYTHON_RUNNER_HARNESS = r"""
import io
import json
import sys
import traceback
from contextlib import redirect_stdout

req = json.loads(sys.stdin.read() or "{}")
code = req.get("code", "")
payload = req.get("payload") or {}

captured = io.StringIO()
ns = {
    "__name__": "__inkling_action__",
    "payload": payload,
}
try:
    with redirect_stdout(captured):
        exec(compile(code, "<inkling_applet_action>", "exec"), ns, ns)
        if callable(ns.get("run")):
            out = ns["run"](payload)
        elif "result" in ns:
            out = ns["result"]
        else:
            out = {"ok": True}
    if out is None:
        out = {"ok": True}
    elif not isinstance(out, dict):
        out = {"ok": True, "value": out}
    elif "ok" not in out:
        out = {"ok": True, **out}
    logs = captured.getvalue().strip()
    if logs and "stdout" not in out:
        out["stdout"] = logs[:4000]
    sys.stdout.write(json.dumps(out, default=str))
except Exception as exc:
    sys.stdout.write(json.dumps({
        "ok": False,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-2000:],
    }))
"""


def execute_python_action(code: str, payload: dict[str, Any], timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
    timeout = max(0.5, min(MAX_TIMEOUT_SECONDS, float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)))
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_py}" if existing_py else repo_root
    env["PYTHONUTF8"] = "1"

    req_json = json.dumps({"code": code, "payload": payload}, default=str)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PYTHON_RUNNER_HARNESS],
            input=req_json,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=repo_root,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Action timed out after {timeout:.1f}s."}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to start Python action runner: {exc}"}

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        err = (proc.stderr or "").strip() or f"Action exited with status {proc.returncode}."
        return {"ok": False, "error": err[:2000]}
    try:
        parsed = json.loads(raw_out)
        if isinstance(parsed, dict):
            return parsed
        return {"ok": True, "value": parsed}
    except Exception:
        return {"ok": proc.returncode == 0, "stdout": raw_out[:MAX_OUTPUT_CHARS]}


def execute_http_action(spec: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    raw_url = _render_template(spec.get("url", ""), payload)
    url = _validate_http_url(str(raw_url))
    method = str(spec.get("method") or "POST").upper()
    if method not in ALLOWED_HTTP_METHODS:
        raise ValueError(f"Unsupported HTTP method '{method}'.")
    headers = _render_template(spec.get("headers") or {}, payload)
    if not isinstance(headers, dict):
        headers = {}
    headers = {str(k): str(v) for k, v in headers.items()}

    timeout = max(0.5, min(MAX_TIMEOUT_SECONDS, float(spec.get("timeout_seconds") or DEFAULT_TIMEOUT_SECONDS)))
    body_tpl = spec.get("body_template")
    req_kwargs: dict[str, Any] = {"headers": headers, "timeout": timeout}
    if method in ("POST", "PUT", "PATCH"):
        if body_tpl is not None:
            rendered_body = _render_template(body_tpl, payload)
            if isinstance(rendered_body, (dict, list)):
                req_kwargs["json"] = rendered_body
            else:
                req_kwargs["content"] = str(rendered_body).encode("utf-8")
        elif payload:
            req_kwargs["json"] = payload

    try:
        with httpx.Client(follow_redirects=False) as client:
            resp = client.request(method, url, **req_kwargs)
    except Exception as exc:
        return {"ok": False, "error": f"HTTP request failed: {exc}"}

    data: Any = None
    content_type = resp.headers.get("content-type", "")
    text = resp.text[:MAX_OUTPUT_CHARS]
    if "json" in content_type.lower():
        try:
            data = resp.json()
        except Exception:
            data = text
    else:
        try:
            data = json.loads(text)
        except Exception:
            data = text

    ok = 200 <= resp.status_code < 300
    out: dict[str, Any] = {
        "ok": ok,
        "status_code": resp.status_code,
        "data": data,
    }
    if not ok:
        out["error"] = f"HTTP {resp.status_code}: {text[:300]}"
    return out


# ---------------------------------------------------------------------------
# Persistent Action Registry
# ---------------------------------------------------------------------------

class AppletActionStore:
    """Thread-safe JSON-persisted registry of user/LLM-created applet actions."""

    def __init__(self, path: str | Path = DEFAULT_ACTIONS_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._actions: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("actions") if isinstance(raw, dict) else None
            if isinstance(items, dict):
                self._actions = {k: v for k, v in items.items() if isinstance(v, dict)}
        except Exception:
            self._actions = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "actions": self._actions}, indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def count(self) -> int:
        with self._lock:
            return len(self._actions)

    def list_actions(self, *, include_code: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for item in sorted(self._actions.values(), key=lambda x: x.get("updated_at", ""), reverse=True):
                row = dict(item)
                if not include_code:
                    row.pop("code", None)
                out.append(row)
            return out

    def get_action(self, name: str) -> dict[str, Any]:
        clean = validate_action_name(name)
        with self._lock:
            if clean not in self._actions:
                raise KeyError(f"Unknown applet action '{clean}'.")
            return dict(self._actions[clean])

    def register_action(
        self,
        *,
        name: str,
        kind: str,
        description: str = "",
        code: str | None = None,
        url: str | None = None,
        method: str = "POST",
        headers: dict[str, Any] | None = None,
        body_template: Any = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        clean_name = validate_action_name(name)
        clean_kind = str(kind or "").strip().lower()
        if clean_kind not in ("python", "http"):
            raise ValueError("Action kind must be 'python' or 'http'.")

        timeout = max(0.5, min(MAX_TIMEOUT_SECONDS, float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)))
        now = _now_iso()

        entry: dict[str, Any] = {
            "name": clean_name,
            "kind": clean_kind,
            "description": str(description or "").strip()[:500],
            "timeout_seconds": timeout,
            "updated_at": now,
        }

        if clean_kind == "python":
            src = str(code or "").strip()
            if not src:
                raise ValueError("Python action requires non-empty `code`.")
            if len(src) > MAX_CODE_CHARS:
                raise ValueError(f"Python action code exceeds {MAX_CODE_CHARS} characters.")
            # Syntax-check immediately so the model gets instant feedback if it wrote invalid Python.
            try:
                compile(src, f"<action:{clean_name}>", "exec")
            except SyntaxError as exc:
                raise ValueError(f"Python syntax error on line {exc.lineno}: {exc.msg}") from exc
            entry["code"] = src
        else:
            clean_url = _validate_http_url(str(url or ""))
            clean_method = str(method or "POST").strip().upper()
            if clean_method not in ALLOWED_HTTP_METHODS:
                raise ValueError(f"Unsupported HTTP method '{clean_method}'.")
            entry["url"] = clean_url
            entry["method"] = clean_method
            if headers is not None:
                if not isinstance(headers, dict):
                    raise ValueError("`headers` must be a JSON object.")
                entry["headers"] = {str(k): str(v) for k, v in headers.items()}
            if body_template is not None:
                entry["body_template"] = body_template

        with self._lock:
            existing = self._actions.get(clean_name)
            if existing is None and len(self._actions) >= MAX_ACTIONS:
                raise ValueError(f"Maximum of {MAX_ACTIONS} registered applet actions reached.")
            entry["created_at"] = existing["created_at"] if existing else now
            self._actions[clean_name] = entry
            self._save()
            return dict(entry)

    def delete_action(self, name: str) -> dict[str, Any]:
        clean = validate_action_name(name)
        with self._lock:
            if clean not in self._actions:
                raise KeyError(f"Unknown applet action '{clean}'.")
            removed = self._actions.pop(clean)
            self._save()
            return dict(removed)

    def run_action(self, name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        action = self.get_action(name)
        args = payload if isinstance(payload, dict) else {"value": payload}
        started = time.perf_counter()
        if action["kind"] == "python":
            res = execute_python_action(
                action["code"],
                args,
                timeout_seconds=action.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
            )
        else:
            res = execute_http_action(action, args)
        res["action"] = action["name"]
        res["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return res
