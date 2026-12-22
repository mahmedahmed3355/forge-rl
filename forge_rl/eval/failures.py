"""Why did an attempt fail? A rule-based classification of trajectories, for reports and `forge failures`.

The categories point at different fixes:

    crashed              infrastructure: sandbox or model backend error           -> fix the setup
    tampering            touched the grader or the reference solution             -> security penalty did its job
    context_exceeded     the conversation outgrew the context window              -> agent.context, max_model_len
    out_of_time          the task's agent time limit ran out                      -> task timeout, slower model
    looping              ran out of turns repeating the same commands             -> exploration, prompt, RL
    out_of_turns         ran out of turns while still trying different things     -> agent.max_turns, efficiency
    no_tool_calls        answered without ever calling a tool                     -> prompt, tool format, warm-up
    malformed_tool_calls wrote something tool-call-like that could not be parsed  -> model.tool_parser, warm-up
    tool_errors          most tool calls were rejected (wrong names / arguments)  -> tool descriptions, warm-up
    gave_up_early        stopped after very few steps                             -> persistence, RL
    near_miss            partial credit >= 0.5                                    -> often one detail away
    partial              some partial credit
    wrong_solution       finished normally, the tests say it is wrong             -> capability: SFT / RL
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

ORDER = ("crashed", "tampering", "context_exceeded", "out_of_time", "looping", "out_of_turns", "no_tool_calls",
         "malformed_tool_calls", "tool_errors", "gave_up_early", "near_miss", "partial", "wrong_solution")
ADVICE = {
    "crashed": "infrastructure errors: check `error` in the trajectories (Docker, model server)",
    "tampering": "attempts touched the grader or the solution and were zeroed",
    "context_exceeded": "conversations outgrew the window: raise model.max_model_len or set agent.context "
                        "(output_budget_chars, compaction)",
    "out_of_time": "the task's agent time limit ran out",
    "looping": "the agent repeated the same commands until out of turns",
    "out_of_turns": "the agent was still working when agent.max_turns ran out",
    "no_tool_calls": "the model answered without using its tools: prompt, tool format or a warm-up",
    "malformed_tool_calls": "tool calls the parser could not read: check `forge check-model` / model.tool_parser",
    "tool_errors": "most tool calls were rejected (unknown tool or bad arguments)",
    "gave_up_early": "the agent stopped after very few steps",
    "near_miss": "half or more of the tests passed: often one detail away",
    "partial": "some tests passed",
    "wrong_solution": "the agent finished but the tests disagree: a capability gap",
}
_CALL_LIKE = re.compile(r"<tool_call>|<function=|\[TOOL_CALLS\]|\"name\"\s*:\s*\"\w+\"\s*,\s*\"(arguments|parameters)\"")
_TOOL_ERROR = re.compile(r'^\{"error": |^error: |Tool \S+ not found', re.MULTILINE)


def _get(trajectory: Any, key: str, default: Any = None) -> Any:
    if isinstance(trajectory, dict):
        return trajectory.get(key, default)
    return getattr(trajectory, key, default)


def _normalise(command: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", command)).strip()[:200]


def is_looping(commands: list[str], window: int = 8) -> bool:
    """The last `window` commands are mostly repeats of one or two commands."""
    recent = [_normalise(c) for c in commands[-window:]]
    if len(recent) < 4:
        return False
    counts = Counter(recent).most_common(2)
    return sum(n for _, n in counts) >= 0.75 * len(recent) and counts[0][1] >= 3


def classify(trajectory: Any) -> str:
    """One failure category for an unsuccessful trajectory ("success" for successful ones)."""
    if _get(trajectory, "success"):
        return "success"
    termination = _get(trajectory, "termination", "done")
    flags = _get(trajectory, "flags") or []
    if termination in ("sandbox_error", "policy_error"):
        return "crashed"
    if any(f.get("severity") == "severe" for f in flags) or (_get(trajectory, "penalty") or 0) > 0:
        return "tampering"
    if termination == "context_exceeded":
        return "context_exceeded"
    if termination == "agent_timeout":
        return "out_of_time"
    commands = _get(trajectory, "commands") or []
    if termination == "max_turns":
        return "looping" if is_looping(commands) else "out_of_turns"
    messages = _get(trajectory, "messages") or []
    assistant = [m for m in messages if m.get("role") == "assistant"]
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    calls = sum(len(m.get("tool_calls") or []) for m in assistant)
    if calls == 0:
        text = "\n".join(m.get("content") or "" for m in assistant)
        return "malformed_tool_calls" if _CALL_LIKE.search(text) else "no_tool_calls"
    errors = sum(1 for m in tool_messages if _TOOL_ERROR.search((m.get("content") or "")[:300]))
    if tool_messages and errors / len(tool_messages) > 0.5:
        return "tool_errors"
    reward = float(_get(trajectory, "verifier_reward", _get(trajectory, "reward", 0.0)) or 0.0)
    if reward >= 0.5:
        return "near_miss"
    if reward > 0:
        return "partial"
    if (_get(trajectory, "turns") or 0) <= 2:
        return "gave_up_early"
    return "wrong_solution"


def failure_summary(trajectories: list[Any]) -> dict[str, Any]:
    """Counts per category and, per task, the most common failure."""
    failed = [t for t in trajectories if not _get(t, "success")]
    counts = Counter(classify(t) for t in failed)
    per_task: dict[str, Counter[str]] = {}
    examples: dict[str, dict[str, Any]] = {}
    for t in failed:
        kind = classify(t)
        per_task.setdefault(_get(t, "task_id"), Counter())[kind] += 1
        examples.setdefault(kind, {"task_id": _get(t, "task_id"), "attempt": _get(t, "attempt"),
                                   "turns": _get(t, "turns"), "last_commands": (_get(t, "commands") or [])[-3:]})
    return {
        "attempts": len(trajectories), "failed": len(failed),
        "categories": {k: counts[k] for k in ORDER if counts.get(k)},
        "per_task": {task: c.most_common(1)[0][0] for task, c in sorted(per_task.items())},
        "examples": examples,
    }
