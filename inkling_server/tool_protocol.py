"""Translate between the OpenAI chat format and Inkling's chat template."""

import json
import uuid


def normalize_message(message):
    role = message.get("role")
    if role == "developer":
        role = "system"
    if role not in ("system", "user", "assistant", "tool"):
        raise ValueError("Supported message roles are system, developer, user, assistant and tool.")
    result = {"role": role, "content": message.get("content")}
    if role == "tool":
        for key in ("name", "tool_call_id"):
            if message.get(key):
                result[key] = message[key]
        if not result.get("name") and not result.get("tool_call_id"):
            raise ValueError("A tool result needs a name or tool_call_id.")
    if role == "assistant" and isinstance(message.get("reasoning_content"), str) and message["reasoning_content"]:
        result["reasoning_content"] = message["reasoning_content"]
    if role == "assistant" and message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = call.get("function", {})
            name = function.get("name")
            args = function.get("arguments", {})
            if args is None:
                args = {}
            elif isinstance(args, str):
                if not args.strip():
                    args = {}
                else:
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError as exc:
                        raise ValueError("Tool call arguments must be valid JSON.") from exc
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                raise ValueError("A tool call needs a function name and object arguments.")
            calls.append({"id": call.get("id"), "type": "function",
                          "function": {"name": name, "arguments": args}})
        result["tool_calls"] = calls
    return result


def openai_tool_calls(parsed, tools):
    allowed = {tool["function"]["name"] for tool in tools}
    result = []
    for call in parsed.get("tool_calls", []):
        function = call.get("function", {})
        name = function.get("name")
        arguments = function.get("arguments", {})
        if name not in allowed or not isinstance(arguments, dict):
            raise ValueError("The model returned an invalid or undeclared tool call.")
        result.append({"id": "call_" + uuid.uuid4().hex, "type": "function",
                       "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    return result
