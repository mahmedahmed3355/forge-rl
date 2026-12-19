"""Turn raw model text into an assistant message with tool calls.

Used for local generation (HF / offline vLLM). Hermes / Qwen style
`<tool_call>{"name": ..., "arguments": {...}}</tool_call>` is the primary
format; a message that is a single bare JSON call is accepted as a fallback.
When TRL is installed, its tokenizer-aware parser is tried first so evaluation
parses exactly like GRPO training does.
"""
from __future__ import annotations

import json
import re
from typing import Any

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _normalize_call(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"command": args} if name == "run_command" else {}
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return {"type": "function", "function": {"name": name, "arguments": args}}


def _loads_lenient(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


def parse_assistant_text(text: str) -> dict[str, Any]:
    """Return {"role": "assistant", "content": str, "tool_calls": [...]?}."""
    visible = _THINK.sub("", text)
    calls = []
    for block in _TOOL_CALL.findall(visible):
        call = _normalize_call(_loads_lenient(block))
        if call:
            calls.append(call)
    content = _TOOL_CALL.sub("", visible).strip()
    if not calls:
        stripped = visible.strip()
        if stripped.startswith(("{", "```")):
            call = _normalize_call(_loads_lenient(stripped))
            if call:
                calls.append(call)
                content = ""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return message


def parse_with_tokenizer(tokenizer: Any, ids: list[int], prefix: list[int], tools: list[Any]) -> dict[str, Any] | None:
    """TRL's parser (same as training); None when unavailable."""
    try:
        from trl.chat_template_utils import add_response_schema, parse_response  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return None
    try:
        if getattr(tokenizer, "response_schema", None) is None and getattr(tokenizer, "response_template", None) is None:
            add_response_schema(tokenizer)
        parsed = parse_response(tokenizer, ids, prefix=prefix, tools=tools)
    except Exception:  # noqa: BLE001 - unknown template: fall back to regex parsing
        return None
    message = {"role": "assistant", "content": parsed.get("content") or ""}
    calls = [c for c in (_normalize_call(c) for c in parsed.get("tool_calls") or []) if c]
    if calls:
        message["tool_calls"] = calls
    return message
