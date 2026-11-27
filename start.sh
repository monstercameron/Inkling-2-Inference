#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "$SCRIPT_DIR/.venv/Scripts/python.exe" ]; then
  PYTHON="$SCRIPT_DIR/.venv/Scripts/python.exe"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
  PYTHON="$SCRIPT_DIR/.venv/bin/python"
else
  echo "The project Python environment is missing. See README.md for setup." >&2
  exit 1
fi

LOAD_MODEL=0
LAUNCH_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --load)
      LOAD_MODEL=1
      ;;
    *)
      LAUNCH_ARGS+=("$arg")
      ;;
  esac
done

"$PYTHON" "$SCRIPT_DIR/launch.py" "${LAUNCH_ARGS[@]}"

if [ "$LOAD_MODEL" -eq 1 ]; then
  "$PYTHON" - <<'PY'
import json, urllib.request
url = "http://127.0.0.1:8297"
with urllib.request.urlopen(url + "/api/status", timeout=5) as r:
    st = json.load(r)
if st.get("state") != "loaded":
    print("Loading Inkling 2 Mini model...")
    req = urllib.request.Request(url + "/api/model/load", method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.load(r)
    print(f"Model state: {res.get('state')}")
PY
fi
