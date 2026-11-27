"""Start the private chat host in the background on Windows."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser
import winreg


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inkling_server.diagnostics import run_cli
EXE = ROOT / "bin" / "inkling-remote.exe"
SETUP = "http://127.0.0.1:8299/"
STARTUP_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
ENTRY = "Inkling Remote"
LOCAL_HTTP = build_opener(ProxyHandler({}))


def running_mode():
    try:
        with LOCAL_HTTP.open(SETUP, timeout=1) as reply:
            if reply.headers.get("X-Inkling-Remote") == "setup":
                return reply.headers.get("X-Inkling-Mode")
    except (OSError, URLError):
        pass
    return None


def start(connect):
    wanted = "tunnel" if connect else "local"
    mode = running_mode()
    if mode:
        if mode != wanted:
            raise RuntimeError(f"Already running in {mode} mode. Stop inkling-remote.exe before switching modes.")
        return
    # Builds the phone app (gwc_assets/dist/mobile.wasm + styles) and bin/inkling-remote.exe.
    subprocess.run(["go", "run", "./tools/build", "-target", "remote"], cwd=ROOT, check=True)
    log = ROOT / "logs" / "remote.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("ab") as output:
        command = [str(EXE)] + (["-connect"] if connect else [])
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=output,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(80):
        if running_mode() == wanted:
            return
        if proc.poll() is not None:
            break
        time.sleep(0.15)
    raise RuntimeError(f"Inkling Remote could not open its setup page. See {log}")


def startup(enable, connect=False):
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, STARTUP_KEY) as key:
        if enable:
            pythonw = Path(sys.executable).with_name("pythonw.exe")
            if not pythonw.is_file():
                raise RuntimeError("The project Python installation needs pythonw.exe for login startup.")
            flags = ["--background"] + (["--connect"] if connect else [])
            command = subprocess.list2cmdline([str(pythonw), str(Path(__file__).resolve()), *flags])
            winreg.SetValueEx(key, ENTRY, 0, winreg.REG_SZ, command)
        else:
            try:
                winreg.DeleteValue(key, ENTRY)
            except FileNotFoundError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--enable-startup", action="store_true")
    choices.add_argument("--disable-startup", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--connect", action="store_true", help="enable the VPS SSH tunnel")
    args = parser.parse_args()
    if args.disable_startup:
        startup(False)
        return
    start(args.connect)
    if args.enable_startup:
        startup(True, args.connect)
    if not args.background:
        webbrowser.open(SETUP)


if __name__ == "__main__":
    run_cli("remote_launcher", main)
