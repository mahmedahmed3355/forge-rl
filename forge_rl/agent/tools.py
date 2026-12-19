"""The agent's single tool and the prompt it sees.

Evaluation, warm-up and GRPO training all use the same system prompt, the same
tool schema and the same observation format, so what the model practises in
training is exactly what it is graded on.
"""
from __future__ import annotations

from typing import Any

from ..env.docker import ExecResult
from ..tasks.model import Task

TOOL_NAME = "run_command"

SYSTEM_PROMPT = """You are an autonomous software engineer working inside a Linux terminal.
Complete the user's task by running shell commands with the `run_command` tool.

How to work:
- Explore first (ls, cat, find), then make changes, then check your own work.
- Each call starts a fresh bash shell in the task's working directory. Files you create
  and packages you install persist; `cd` and exported variables do not, so chain steps
  in one command (`cd app && make test`).
- Prefer non-interactive commands. Never start editors or programs that wait for input.
- Keep going until the task is fully done. When you are finished, reply with a short
  summary and do not call the tool again."""


def run_command(command: str) -> str:
    """Run a bash command in the task's Linux terminal and return its exit code and output.

    Args:
        command: The bash command to execute, for example `ls -la` or `python3 app.py`.
    """
    raise NotImplementedError("schema-only function; the sandbox executes the command")


_STATIC_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Run a bash command in the task's Linux terminal and return its exit code and output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description":
                                       "The bash command to execute, for example `ls -la` or `python3 app.py`."}},
            "required": ["command"],
        },
    },
}


def tool_schema() -> dict[str, Any]:
    """Same schema TRL derives from TerminalEnv.run_command (via transformers.get_json_schema)."""
    try:
        from transformers.utils import get_json_schema  # noqa: PLC0415
        return get_json_schema(run_command)
    except Exception:  # noqa: BLE001 - transformers missing: identical static copy
        return _STATIC_SCHEMA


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
