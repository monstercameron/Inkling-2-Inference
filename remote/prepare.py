"""Generate local connection settings and a public-only VPS deployment bundle."""

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inkling_server.diagnostics import run_cli


def hostname(value):
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", value):
        raise argparse.ArgumentTypeError("Enter a hostname or IPv4 address.")
    return value.lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, type=hostname)
    parser.add_argument("--ssh-host", required=True, type=hostname)
    args = parser.parse_args()
    settings = Path(os.environ["APPDATA"]) / "Inkling Studio" / "remote-host.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    key = Path.home() / ".ssh" / "inkling_remote_ed25519"
    key.parent.mkdir(parents=True, exist_ok=True)
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key),
                        "-N", "", "-C", "inkling-remote"], check=True)
    public_key = key.with_suffix(".pub").read_text().strip().split()
    if len(public_key) < 2 or public_key[0] != "ssh-ed25519":
        raise ValueError("Expected the dedicated public Ed25519 key.")
    if settings.exists():
        config = json.loads(settings.read_text(encoding="utf-8"))
        if (config["Domain"], config["SSHHost"], config["Identity"]) != (args.domain, args.ssh_host, str(key)):
            raise ValueError("Existing remote-host.json targets a different server. Review it before changing the target.")
    else:
        config = {"Domain": args.domain, "SSHHost": args.ssh_host, "Identity": str(key),
                  "Code": f"{secrets.randbelow(100_000_000):08d}", "SessionKey": secrets.token_urlsafe(32)}
        with settings.open("x", encoding="utf-8") as out:
            json.dump(config, out, indent=2)

    bundle = ROOT / "bin" / "inkling-vps"
    bundle.mkdir(parents=True, exist_ok=True)
    replacements = {"PHONE_HOST": args.domain, "TUNNEL_HOST": args.ssh_host,
                    "PUBLIC_KEY": " ".join(public_key[:2])}
    for path in (ROOT / "remote" / "deploy").iterdir():
        data = path.read_text(encoding="utf-8")
        for name, value in replacements.items():
            data = data.replace("{{" + name + "}}", value)
        (bundle / path.name).write_text(data, encoding="utf-8", newline="\n")
    print(f"Prepared local settings and {bundle}")


if __name__ == "__main__":
    run_cli("remote_setup", main)
