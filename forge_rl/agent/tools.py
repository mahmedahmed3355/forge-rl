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
import json
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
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


def mcp_list_tools() -> str:
    """List the tools offered by this task's MCP servers, with their arguments."""
    raise NotImplementedError("schema-only function")


def mcp_call_tool(server: str, tool: str, arguments: dict) -> str:
    """Call a tool of one of this task's MCP servers and return its result.

    Args:
        server: The MCP server name, as shown by mcp_list_tools.
        tool: The tool name.
        arguments: The tool's arguments as a JSON object.
    """
    raise NotImplementedError("schema-only function")


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class Tool:
    """A tool the agent can call.

    * Sandbox tools set `build`: arguments -> (shell command run in the task container as the agent user,
      text logged for reward-hacking checks). `render` turns the result into what the model sees.
    * Host tools set `host_fn`: (arguments, task) -> text, run in the forge process (e.g. a search API).
      They never touch the task container.
    The schema comes from `schema_fn`'s signature and Google-style docstring.
    """
    name: str
    schema_fn: Callable[..., str]
    build: Callable[[dict[str, Any]], tuple[str, str]] | None = None
    render: Callable[[ExecResult, int], str] | None = None
    host_fn: Callable[[dict[str, Any], Any], str] | None = None

    def __post_init__(self) -> None:
        if (self.build is None) == (self.host_fn is None):
            raise ValueError(f"tool {self.name!r}: set exactly one of build (sandbox tool) or host_fn (host tool)")

    def show(self, result: ExecResult, max_chars: int) -> str:
        return (self.render or format_observation)(result, max_chars)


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


MCP_TOOLS = ("mcp_list_tools", "mcp_call_tool")
_MCP_CLIENT: str | None = None


def _mcp_command(*args: str) -> str:
    """Run forge's MCP client inside the container (task MCP servers are only reachable from there)."""
    global _MCP_CLIENT
    if _MCP_CLIENT is None:
        source = (Path(__file__).parent / "mcp_client.py").read_bytes()
        _MCP_CLIENT = base64.b64encode(source).decode()
    quoted = " ".join(shlex.quote(a) for a in args)
    return ("if ! command -v python3 >/dev/null 2>&1; then echo 'error: the MCP tools need python3 in the task "
            f"image' >&2; exit 127; fi; printf '%s' {_MCP_CLIENT} | base64 -d | python3 - {quoted}")


def _build_mcp_list(args: dict[str, Any]) -> tuple[str, str]:
    return _mcp_command("list"), "mcp_list_tools"


def _build_mcp_call(args: dict[str, Any]) -> tuple[str, str]:
    server, tool = _require_str(args, "server"), _require_str(args, "tool")
    arguments = args.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ToolError(f"arguments must be a JSON object: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ToolError("arguments must be a JSON object")
    payload = json.dumps(arguments, ensure_ascii=False)
    return _mcp_command("call", server, tool, payload), f"mcp_call_tool {server} {tool} {payload[:200]}"


def _render_mcp(result: ExecResult, max_chars: int) -> str:
    text = (result.stdout or result.stderr or "").strip() or f"(exit code {result.exit_code}, no output)"
    if result.timed_out:
        text = "error: the MCP call timed out. " + text
    return truncate_middle(text, max_chars)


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
register(Tool("mcp_list_tools", mcp_list_tools, _build_mcp_list, _render_mcp))
register(Tool("mcp_call_tool", mcp_call_tool, _build_mcp_call, _render_mcp))


def sandbox_tool(fn: Callable[..., str] | None = None, *, name: str | None = None,
                 render: Callable[[ExecResult, int], str] | None = None) -> Any:
    """Decorator for a plugin tool that runs in the task container.

    The function receives the model's arguments and returns the shell command to run (as the agent
    user, with the same limits as run_command). Its signature and docstring are what the model sees::

        @sandbox_tool
        def search_code(pattern: str, path: str = ".") -> str:
            \"\"\"Search the code for a regular expression and return matching lines.

            Args:
                pattern: Extended regular expression to look for.
                path: Directory or file to search.
            \"\"\"
            return f"grep -rnE -- {shlex.quote(pattern)} {shlex.quote(path)} | head -n 200"

    Raise ToolError for bad arguments: the message goes back to the model and nothing runs.
    """
    def wrap(func: Callable[..., str]) -> Tool:
        def build(args: dict[str, Any]) -> tuple[str, str]:
            command = func(**args)
            if not isinstance(command, str):
                raise ToolError(f"{func.__name__} must return a shell command string")
            return command, command
        return Tool(name or func.__name__, func, build=build, render=render)
    return wrap(fn) if fn is not None else wrap


def host_tool(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Decorator for a plugin tool that runs in the forge process, not in the container.

    Use it for things the sandbox cannot or should not do: query documentation, call an API, do math.
    The function receives the model's arguments and returns the text the model sees. It must be
    thread-safe (rollouts run concurrently) and must not give the model access to the task's tests
    or solution.
    """
    def wrap(func: Callable[..., Any]) -> Tool:
        return Tool(name or func.__name__, func, host_fn=lambda args, task: str(func(**args)))
    return wrap(fn) if fn is not None else wrap


def resolve_tool(spec: str | Tool) -> Tool:
    """A Tool, a built-in tool name, or a plugin: 'module:attribute' / entry point in group forge_rl.tools."""
    if isinstance(spec, Tool):
        return spec
    if spec in TOOLS:
        return TOOLS[spec]
    from ..plugins import load_object
    tool = load_object(spec, "forge_rl.tools")
    if not isinstance(tool, Tool):
        raise ValueError(f"{spec!r} is not a forge_rl.agent.tools.Tool (got {type(tool).__name__})")
    return tool


def get_tools(names: list[str | Tool] | list[str]) -> list[Tool]:
    tools = [resolve_tool(name) for name in names]
    seen: set[str] = set()
    for tool in tools:
        if tool.name in seen:
            raise ValueError(f"two tools are named {tool.name!r}")
        seen.add(tool.name)
    return tools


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
        if name == "self":
            continue
        prop = _json_type(param.annotation)
        if name in arg_docs:
            prop["description"] = arg_docs[name]
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    function: dict[str, Any] = {"name": fn.__name__, "description": description, "parameters": parameters}
    returns = inspect.signature(fn).return_annotation
    if returns is not inspect.Signature.empty:
        function["return"] = _json_type(returns)
    return {"type": "function", "function": function}


def schema_for(tool: Tool) -> dict[str, Any]:
    """The schema the model sees; identical to what TRL derives from TerminalEnv's method."""
    schema = build_schema(tool.schema_fn)
    schema["function"]["name"] = tool.name
    return schema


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
def bind_arguments(tool: Tool, args: dict[str, Any]) -> dict[str, Any]:
    """Check the model's arguments against the tool's signature and fill in defaults."""
    try:
        bound = inspect.signature(tool.schema_fn).bind(**args)
    except TypeError as exc:
        raise ToolError(f"{tool.name}: {exc}") from exc
    bound.apply_defaults()
    return dict(bound.arguments)


def prepare_call(call: dict[str, Any], tools: dict[str, Tool]) -> tuple[Tool, dict[str, Any]]:
    """Validate a parsed tool call against the agent's tools. Returns (tool, arguments) or raises ToolError."""
    fn = call.get("function", {}) if isinstance(call, dict) else {}
    name, args = fn.get("name"), fn.get("arguments") or {}
    if name not in tools:
        raise ToolError(f"Tool {name} not found. Available tools: {', '.join(tools)}.")
    if not isinstance(args, dict):
        raise ToolError("tool arguments must be a JSON object")
    tool = tools[name]
    return tool, bind_arguments(tool, args)


def host_call(tool: Tool, args: dict[str, Any], task: Any, max_chars: int) -> tuple[str, str]:
    """Run a host tool; errors become text for the model. Returns (observation, logged text)."""
    assert tool.host_fn is not None
    logged = f"{tool.name} {json.dumps(args, ensure_ascii=False)[:300]}"
    try:
        return truncate_middle(str(tool.host_fn(args, task)), max_chars), logged
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}", logged
