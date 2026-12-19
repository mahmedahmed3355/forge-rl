"""The agent's tools and the prompt it sees.

Tools live in a registry: each one has a schema function (signature + Google-style
docstring, which `transformers.get_json_schema` turns into the JSON schema TRL and
the chat template use) and an implementation that turns the call into a shell
command for the sandbox. Evaluation, warm-up and GRPO training all read the same
registry, so the model is graded with exactly the tools it practised with.

Add a tool by writing one schema function and one `build` function and calling
`register(...)`; the agent loop and the TRL environment pick it up from
`agent.tools` in the config without other changes.
"""
from __future__ import annotations

import base64
import inspect
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..env.docker import ExecResult
from ..tasks.model import Task

TOOL_NAME = "run_command"          # the default, always-available tool
MAX_WRITE_BYTES = 512 * 1024

SYSTEM_PROMPT = """You are an autonomous software engineer working inside a Linux terminal.
Complete the user's task by calling the tools you are given.

How to work:
- Explore first (ls, cat, find), then make changes, then check your own work.
- Each command starts a fresh bash shell in the task's working directory. Files you create
  and packages you install persist; `cd` and exported variables do not, so chain steps
  in one command (`cd app && make test`).
- Prefer non-interactive commands. Never start editors or programs that wait for input.
- Keep going until the task is fully done. When you are finished, reply with a short
  summary and do not call a tool again."""


# ----------------------------------------------------------------- schemas
def run_command(command: str) -> str:
    """Run a bash command in the task's Linux terminal and return its exit code and output.

    Args:
        command: The bash command to execute, for example `ls -la` or `python3 app.py`.
    """
    raise NotImplementedError("schema-only function; the sandbox executes the command")


def read_file(path: str) -> str:
    """Read a text file from the task's machine and return its contents.

    Args:
        path: Absolute path, or a path relative to the task's working directory.
    """
    raise NotImplementedError("schema-only function")


def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file on the task's machine with exactly the given content.

    Args:
        path: Absolute path, or a path relative to the task's working directory. Parent directories are created.
        content: The complete new content of the file.
    """
    raise NotImplementedError("schema-only function")


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class Tool:
    name: str
    schema_fn: Callable[..., str]
    # Turns validated arguments into (shell command for the sandbox, text logged for hacking checks).
    build: Callable[[dict[str, Any]], tuple[str, str]]
    # Formats the sandbox result for the model.
    render: Callable[[ExecResult, int], str]


class ToolError(ValueError):
    """Bad arguments: the message is shown to the model, nothing is executed."""


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ToolError(f"argument '{key}' must be a string")
    return value


def _build_run(args: dict[str, Any]) -> tuple[str, str]:
    command = _require_str(args, "command")
    return command, command


def _build_read(args: dict[str, Any]) -> tuple[str, str]:
    path = _require_str(args, "path")
    quoted = shlex.quote(path)
    return f"if [ -f {quoted} ]; then cat -- {quoted}; else echo 'no such file: '{quoted} >&2; exit 1; fi", f"cat {path}"


def _build_write(args: dict[str, Any]) -> tuple[str, str]:
    path = _require_str(args, "path")
    content = _require_str(args, "content")
    data = content.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        raise ToolError(f"content is {len(data)} bytes; write_file accepts at most {MAX_WRITE_BYTES}")
    quoted = shlex.quote(path)
    payload = base64.b64encode(data).decode()
    command = (f"mkdir -p \"$(dirname -- {quoted})\" && printf '%s' {payload} | base64 -d > {quoted} "
               f"&& echo \"wrote $(wc -c < {quoted}) bytes to \"{quoted}")
    return command, f"write_file {path}"


def _render_command(result: ExecResult, max_chars: int) -> str:
    return format_observation(result, max_chars)


def _render_read(result: ExecResult, max_chars: int) -> str:
    if result.exit_code != 0:
        return f"error: {result.output.strip()[:500] or 'could not read the file'}"
    return truncate_middle(result.stdout, max_chars) if result.stdout else "(empty file)"


TOOLS: dict[str, Tool] = {}


def register(tool: Tool) -> None:
    TOOLS[tool.name] = tool


register(Tool("run_command", run_command, _build_run, _render_command))
register(Tool("read_file", read_file, _build_read, _render_read))
register(Tool("write_file", write_file, _build_write, _render_command))


def get_tools(names: list[str]) -> list[Tool]:
    return [TOOLS[name] for name in names]


# ------------------------------------------------------------------ schemas
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(annotation: Any) -> dict[str, Any]:
    if isinstance(annotation, str):                      # postponed annotations ("str")
        annotation = {"str": str, "int": int, "float": float, "bool": bool, "list": list, "dict": dict}.get(
            annotation, annotation)
    if annotation not in _JSON_TYPES:
        raise TypeError(f"tool parameters must be str, int, float, bool, list or dict, got {annotation!r}")
    return {"type": _JSON_TYPES[annotation]}


def build_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """JSON schema from a function's signature and Google-style docstring.

    Produces the same output as `transformers.utils.get_json_schema` for the simple tools used here
    (checked by tests/test_core.py), so the registry works without transformers installed.
    """
    doc = inspect.getdoc(fn) or ""
    head, _, rest = doc.partition("Args:")
    description = " ".join(head.split())
    arg_docs: dict[str, str] = {}
    current = None
    for line in rest.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.endswith(":") and stripped[:-1] in ("Returns", "Raises", "Yields"):
            break
        name, sep, text = stripped.partition(":")
        if sep and name.isidentifier() and name in inspect.signature(fn).parameters:
            current = name
            arg_docs[name] = text.strip()
        elif current:
            arg_docs[current] = f"{arg_docs[current]} {stripped}"
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        prop = _json_type(param.annotation)
        if name in arg_docs:
            prop["description"] = arg_docs[name]
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)
    function: dict[str, Any] = {"name": fn.__name__, "description": description,
                                "parameters": {"type": "object", "properties": properties, "required": required}}
    returns = inspect.signature(fn).return_annotation
    if returns is not inspect.Signature.empty:
        function["return"] = _json_type(returns)
    return {"type": "function", "function": function}


def schema_for(tool: Tool) -> dict[str, Any]:
    """The schema the model sees; identical to what TRL derives from TerminalEnv's method."""
    return build_schema(tool.schema_fn)


def tool_schemas(names: list[str] | None = None) -> list[dict[str, Any]]:
    return [schema_for(tool) for tool in get_tools(names or [TOOL_NAME])]


def tool_schema() -> dict[str, Any]:
    return schema_for(TOOLS[TOOL_NAME])


# ------------------------------------------------------------------ prompts
def build_messages(task: Task, system_prompt: str | None = None) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
        {"role": "user", "content": task.instruction},
    ]


def truncate_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    dropped = len(text) - limit
    return f"{text[:head]}\n[... {dropped} characters truncated ...]\n{text[-tail:]}"


def format_observation(result: ExecResult, max_chars: int) -> str:
    body = result.output.rstrip("\n")
    lines = [f"exit_code: {result.exit_code}"]
    if result.timed_out:
        lines.append(f"[command timed out after {int(result.duration_sec)}s and was killed]")
    lines.append(truncate_middle(body, max_chars) if body else "(no output)")
    return "\n".join(lines)


# ------------------------------------------------------------------ dispatch
def prepare_call(call: dict[str, Any], enabled: list[str]) -> tuple[Tool, str, str]:
    """Validate a parsed tool call. Returns (tool, shell command, logged text) or raises ToolError."""
    fn = call.get("function", {}) if isinstance(call, dict) else {}
    name, args = fn.get("name"), fn.get("arguments") or {}
    if name not in enabled or name not in TOOLS:
        raise ToolError(f"Tool {name} not found. Available tools: {', '.join(enabled)}.")
    if not isinstance(args, dict):
        raise ToolError("tool arguments must be a JSON object")
    tool = TOOLS[name]
    command, logged = tool.build(args)
    return tool, command, logged
