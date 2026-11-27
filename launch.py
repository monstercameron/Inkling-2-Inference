"""Start or reuse the local Inkling Studio server and optionally open it."""

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

from inkling_server.diagnostics import record
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BIND_HOST = "0.0.0.0"
HOST = "127.0.0.1"
PORT = 8297
URL = f"http://{HOST}:{PORT}"
LOG_FILE = ROOT / "logs" / "server.log"


def _get_json(path):
    with urllib.request.urlopen(URL + path, timeout=1) as response:
        return json.load(response)


def running():
    """Check both app status and the model identity before reusing a port."""
    try:
        status = _get_json("/api/status")
        models = _get_json("/v1/models")
        entries = models.get("data") if isinstance(models, dict) else None
        return (isinstance(status, dict) and status.get("state") in
                {"unloaded", "loading", "loaded", "unloading", "error"} and
                isinstance(entries, list) and
                any(item.get("id") == "inkling-2-mini" for item in entries if isinstance(item, dict)))
    except (OSError, ValueError, urllib.error.URLError):
        return False


def port_in_use():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(1)
        return connection.connect_ex((HOST, PORT)) == 0


def _server_python():
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        sibling = exe.with_name("python.exe")
        if sibling.is_file():
            return str(sibling)
    return sys.executable


def _notify_error(message):
    print(f"Inkling Studio could not start: {message}", file=sys.stderr)
    if sys.platform == "win32" and Path(sys.executable).name.lower() == "pythonw.exe":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, str(message), "Inkling Studio", 0x10)
        except Exception:
            pass


def start_server(timeout=30, bind_host=BIND_HOST):
    if running():
        return False
    if port_in_use():
        raise RuntimeError(f"Port {PORT} is already in use, but the service is not Inkling Studio. Stop the other service or try again when it is ready.")

    LOG_FILE.parent.mkdir(exist_ok=True)
    creationflags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )
    with LOG_FILE.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [_server_python(), "-m", "inkling_server.managed", "--host", bind_host, "--port", str(PORT)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if running():
            return True
        if process.poll() is not None:
            raise RuntimeError(f"The server exited during startup. Check {LOG_FILE}.")
        time.sleep(0.25)
    raise RuntimeError(f"The server did not become ready within {timeout} seconds. Check {LOG_FILE}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start Inkling Studio on the local computer and LAN.")
    parser.add_argument("--no-browser", action="store_true", help="Start the server without opening a browser.")
    parser.add_argument("--host", default=BIND_HOST, help="Bind address (default 0.0.0.0 for LAN access; use 127.0.0.1 for localhost-only).")
    args = parser.parse_args(argv)
    try:
        started = start_server(bind_host=args.host)
    except (OSError, RuntimeError) as error:
        record("ERROR", "launcher", "startup.failed", "Studio could not start. Check the backend port and server startup events.", error=error)
        _notify_error(error)
        return 1
    print(f"{'Started' if started else 'Using existing'} Inkling Studio server at {URL} (bound to {args.host}:{PORT}).")
    record("INFO", "launcher", "server.started" if started else "server.reused", "Studio responded to its identity and model checks.")
    if not args.no_browser:
        try:
            opened = webbrowser.open(URL)
        except webbrowser.Error:
            opened = False
        if not opened:
            print(f"Open {URL} in a browser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
