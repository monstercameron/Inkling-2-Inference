"""Download the pinned KnowLine checkpoint and its official serving files."""
from huggingface_hub import snapshot_download
from inkling_server.decision import MODEL_ID, MODEL_PATH

REVISION = "890ecc3765a16c8e22b884807e19827fa695eb9a"

if __name__ == "__main__":
    path = snapshot_download(
        MODEL_ID, revision=REVISION, local_dir=MODEL_PATH,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors", "knowline_server.py", "knowline_layout.py", "LICENSE"],
    )
    print(f"Installed KnowLine at {path}")
