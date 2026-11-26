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
from pathlib import Path


ROOT = Path(__file__).resolve().parent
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


def start_server(timeout=30):
    if running():
        return False
    if port_in_use():
        raise RuntimeError(f"Port {PORT} is already in use, but the service is not Inkling Studio. Stop the other service or try again when it is ready.")

    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "inkling_server.app:app", "--host", HOST, "--port", str(PORT)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
    parser = argparse.ArgumentParser(description="Start Inkling Studio on the local computer.")
    parser.add_argument("--no-browser", action="store_true", help="Start the server without opening a browser.")
    args = parser.parse_args(argv)
    try:
        started = start_server()
    except (OSError, RuntimeError) as error:
        print(f"Inkling Studio could not start: {error}", file=sys.stderr)
        return 1
    print(f"{'Started' if started else 'Using existing'} Inkling Studio server at {URL}.")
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
