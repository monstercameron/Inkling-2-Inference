"""Interactive terminal client for the local Inkling API."""

import argparse
import base64
import json
import mimetypes
from pathlib import Path

import httpx

from inkling_server.diagnostics import run_cli


def main():
    parser = argparse.ArgumentParser(description="Chat with the local Inkling 2 Mini server")
    parser.add_argument("--url", default="http://127.0.0.1:8297", help="Server address")
    parser.add_argument("--load", action="store_true", help="Load the model if it is not loaded")
    parser.add_argument("--image", type=Path, help="Attach an image to the first message")
    parser.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    root = args.url.rstrip("/")
    messages = []
    with httpx.Client(timeout=None) as client:
        state = client.get(root + "/api/status").json()
        if state["state"] != "loaded" and args.load:
            print("Loading Inkling 2 Mini...", flush=True)
            response = client.post(root + "/api/model/load")
            response.raise_for_status()
        elif state["state"] != "loaded":
            parser.error("The model is not loaded. Load it in the interface or use --load.")
        print("Inkling 2 Mini. Type /exit to quit or /new to clear the conversation.")
        while True:
            try:
                prompt = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt == "/exit":
                break
            if prompt == "/new":
                messages.clear()
                continue
            if not prompt:
                continue
            content = prompt
            if args.image:
                mime = mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
                encoded = base64.b64encode(args.image.read_bytes()).decode("ascii")
                content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                           {"type": "text", "text": prompt}]
                args.image = None
            messages.append({"role": "user", "content": content})
            payload = {"model": "inkling-2-mini", "messages": messages, "stream": True}
            if args.reasoning_effort:
                payload["reasoning_effort"] = args.reasoning_effort
            if args.max_tokens:
                payload["max_tokens"] = args.max_tokens
            pieces = []
            print("Inkling: ", end="", flush=True)
            with client.stream("POST", root + "/v1/chat/completions", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise RuntimeError(event["error"]["message"])
                    text = event["choices"][0]["delta"].get("content", "")
                    pieces.append(text)
                    print(text, end="", flush=True)
            print()
            messages.append({"role": "assistant", "content": "".join(pieces)})


if __name__ == "__main__":
    run_cli("chat_cli", main)
