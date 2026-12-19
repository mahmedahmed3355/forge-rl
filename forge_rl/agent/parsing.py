"""Turn raw model text into an assistant message with tool calls.

Used for local generation (HF / offline vLLM) and for endpoints that return tool
calls as text. When TRL knows the model's chat template, its tokenizer-aware
parser is tried first, so evaluation parses exactly like GRPO training does.
Otherwise the format comes from `model.tool_parser`:

    hermes       <tool_call>{"name": "run_command", "arguments": {...}}</tool_call>   (Qwen2.5/3, Hermes, many)
    qwen3_coder  <tool_call><function=run_command><parameter=command>ls</parameter></function></tool_call>
    mistral      [TOOL_CALLS][{"name": ..., "arguments": {...}}]  or  [TOOL_CALLS]name[ARGS]{...}
    json         the whole reply is one JSON call (optionally in a ``` block)
    auto         try all of the above
"""
from __future__ import annotations

import json
import re
from typing import Any

PARSERS = ("auto", "hermes", "qwen3_coder", "mistral", "json")

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)
_MISTRAL = re.compile(r"\[TOOL_CALLS\]")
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


def _xml_value(raw: str) -> Any:
    """qwen3_coder parameters are text; JSON-looking values (numbers, lists, objects) are decoded."""
    value = raw.strip("\n")
    stripped = value.strip()
    if stripped[:1] in "[{" or stripped in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?", stripped or "x"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return value


def _parse_qwen3_coder(text: str) -> tuple[list[dict[str, Any]], str]:
    calls = []
    for name, body in _FUNCTION.findall(text):
        args = {key: _xml_value(value) for key, value in _PARAMETER.findall(body)}
        calls.append({"type": "function", "function": {"name": name.strip(), "arguments": args}})
    if not calls:
        return [], text
    content = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", text, flags=re.DOTALL)
    content = _FUNCTION.sub("", content)
    return calls, content.strip()


def _parse_hermes(text: str) -> tuple[list[dict[str, Any]], str]:
    calls = []
    for block in _TOOL_CALL.findall(text):
        if block.lstrip().startswith("<function="):
            continue                       # qwen3_coder XML inside <tool_call>
        call = _normalize_call(_loads_lenient(block))
        if call:
            calls.append(call)
    if not calls:
        return [], text
    return calls, _TOOL_CALL.sub("", text).strip()


def _parse_mistral(text: str) -> tuple[list[dict[str, Any]], str]:
    parts = _MISTRAL.split(text)
    if len(parts) < 2:
        return [], text
    content, calls = parts[0].strip(), []
    for part in parts[1:]:
        part = part.strip()
        if "[ARGS]" in part:                # newer format: name[ARGS]{json}
            name, _, args = part.partition("[ARGS]")
            call = _normalize_call({"name": name.strip(), "arguments": _loads_lenient(args)})
            if call:
                calls.append(call)
            continue
        loaded = _loads_lenient_list(part)
        for item in loaded if isinstance(loaded, list) else [loaded]:
            call = _normalize_call(item)
            if call:
                calls.append(call)
    return calls, content


def _parse_json(text: str) -> tuple[list[dict[str, Any]], str]:
    stripped = text.strip()
    if not stripped.startswith(("{", "[", "```")):
        return [], text
    loaded = _loads_lenient_list(stripped)
    items = loaded if isinstance(loaded, list) else [loaded]
    calls = [c for c in (_normalize_call(i) for i in items) if c]
    return (calls, "") if calls else ([], text)


def _loads_lenient_list(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    if text.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            end = text.rfind("]")
            if end > 0:
                try:
                    return json.loads(text[:end + 1])
                except json.JSONDecodeError:
                    pass
    return _loads_lenient(text)


_PARSER_FUNCS = {"qwen3_coder": _parse_qwen3_coder, "hermes": _parse_hermes,
                 "mistral": _parse_mistral, "json": _parse_json}


def parse_assistant_text(text: str, parser: str = "auto") -> dict[str, Any]:
    """Return {"role": "assistant", "content": str, "tool_calls": [...]?}."""
    if parser not in PARSERS:
        raise ValueError(f"unknown tool parser {parser!r}; choose from {', '.join(PARSERS)}")
    visible = _THINK.sub("", text)
    order = list(_PARSER_FUNCS) if parser == "auto" else [parser]
    for name in order:
        calls, content = _PARSER_FUNCS[name](visible)
        if calls:
            return {"role": "assistant", "content": content, "tool_calls": calls}
    return {"role": "assistant", "content": visible.strip()}


def parse_with_tokenizer(tokenizer: Any, ids: list[int], prefix: list[int], tools: list[Any]) -> dict[str, Any] | None:
    """TRL's parser (same as training); None when unavailable."""
    try:
        from trl.chat_template_utils import add_response_schema, parse_response
    except Exception:
        return None
    try:
        if getattr(tokenizer, "response_schema", None) is None and getattr(tokenizer, "response_template", None) is None:
            add_response_schema(tokenizer)
        parsed = parse_response(tokenizer, ids, prefix=prefix, tools=tools)
    except Exception:
        return None
    message = {"role": "assistant", "content": parsed.get("content") or ""}
    calls = [c for c in (_normalize_call(c) for c in parsed.get("tool_calls") or []) if c]
    if calls:
        message["tool_calls"] = calls
    return message
