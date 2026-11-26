"""Select complete older conversation turns for non-destructive summarization."""

import hashlib
import json


def compaction_plan(messages, keep_turns):
    # Keep all explicit system/developer instructions and everything before the
    # last one in their original order. Split only at user turns, so an assistant
    # tool call and its results cannot be separated by the boundary.
    last_instruction = max((i for i, msg in enumerate(messages) if msg.get("role") in ("system", "developer")), default=-1)
    starts = [i for i, msg in enumerate(messages) if i > last_instruction and msg.get("role") == "user"]
    if len(starts) <= keep_turns:
        return None
    start, end = starts[0], starts[-keep_turns]
    return messages[:start], messages[start:end], messages[end:]


def message_hashes(messages):
    return tuple(hashlib.sha256(json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest() for message in messages)
