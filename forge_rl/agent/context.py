"""Keeping long episodes inside the model's context window.

Long-horizon tasks run for hundreds of tool calls; tool output is what fills the context. Two mechanisms:

1. Observation shaping (`ObservationBudget`), applied the same way in forge's own loop and in the GRPO
   environment, so the model is trained on exactly the observations it is evaluated with:
   * identical repeated lines collapse ("[previous line repeated 57 more times]"); long runs of lines that
     differ only in numbers (progress bars, counters) keep their first and last lines; diagnostic lines
     (errors, failures, assertions, warnings, diffs) are never folded;
   * every output is cut to `agent.max_output_chars`, keeping the head and the tail;
   * with `agent.context.output_budget_chars`, once an episode has received that much tool output, later
     outputs are cut to `min_output_chars`: the agent keeps working, it just sees less of each output.

2. History compaction (`elide_history`), forge's own loop only (evaluation, `forge collect`, warm-up data):
   when the conversation nears `compact_at` of `model.max_model_len`, the output of older tool calls is
   replaced by a one-line stub; the instructions, every tool call the model made and the last
   `keep_recent_turns` turns stay as they were. TRL's GRPO loop cannot rewrite history, so GRPO rollouts
   do not compact: keep GRPO episodes inside the window with the observation budget.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .tools import truncate_middle

_DIGITS = re.compile(r"\d+")
ELIDED = "[output elided to save context: {chars} characters"


# Lines that may carry the one fact the agent needs: never folded into "similar lines".
_SIGNAL = re.compile(r"error|fail|exception|traceback|assert|warn|panic|fatal|denied|refused|not found|no such|"
                     r"expected|mismatch|undefined|segmentation|abort|killed|timed? ?out|invalid|cannot|can't|"
                     r"unable|missing|differ|^\s*[-+]{1,3}\s|^E\s", re.IGNORECASE)


def _frames(text: str) -> list[str]:
    """Split into lines; a line redrawn with carriage returns (progress bars) keeps only its last frame."""
    lines = []
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if "\r" in line:
            line = line.rsplit("\r", 1)[-1]
        lines.append(line)
    return lines


def collapse_repeats(text: str, min_run: int = 3, similar_run: int = 10, keep: int = 3) -> str:
    """Shorten repetitive output without hiding information:

    * identical consecutive lines (min_run or more) become one line plus "[previous line repeated N more
      times]": nothing is lost but the count, which is given;
    * long runs (similar_run or more) of lines that differ only in their numbers (progress, counters,
      timestamps) keep their first and last `keep` lines plus a count, unless any line in the run looks like
      a diagnostic (error, failure, assertion, warning, diff line...): those runs are always kept whole.
    """
    lines = _frames(text)
    exact: list[str] = []
    i = 0
    while i < len(lines):
        j = i + 1
        while j < len(lines) and lines[j] == lines[i]:
            j += 1
        if j - i >= min_run and lines[i].strip():
            exact += [lines[i], f"[previous line repeated {j - i - 1} more time(s)]"]
        else:
            exact += lines[i:j]
        i = j
    out: list[str] = []
    i = 0
    while i < len(exact):
        key = _DIGITS.sub("#", exact[i].strip())
        j = i + 1
        while j < len(exact) and _DIGITS.sub("#", exact[j].strip()) == key:
            j += 1
        run = exact[i:j]
        if (len(run) >= similar_run and key and key != exact[i].strip()
                and not any(_SIGNAL.search(line) for line in run)):
            out += [*run[:keep], f"[{len(run) - 2 * keep} similar line(s) omitted: only numbers differ]", *run[-keep:]]
        else:
            out += run
        i = j
    return "\n".join(out)


class ObservationBudget:
    """Per-episode observation shaping; one instance per episode."""

    def __init__(self, agent_cfg: Any):
        self.max_chars = int(agent_cfg.max_output_chars)
        ctx = agent_cfg.context
        self.budget = int(ctx.output_budget_chars)
        self.min_chars = min(int(ctx.min_output_chars), self.max_chars)
        self.collapse = bool(ctx.collapse_repeats)
        self.used = 0

    @property
    def render_limit(self) -> int:
        """How much to render before shaping (collapsing first keeps more real content)."""
        return self.max_chars * 4 if self.collapse else self.limit()

    def limit(self) -> int:
        if self.budget <= 0:
            return self.max_chars
        return max(self.min_chars, min(self.max_chars, self.budget - self.used))

    def shape(self, text: str) -> str:
        if self.collapse:
            text = collapse_repeats(text)
        text = truncate_middle(text, self.limit())
        self.used += len(text)
        return text


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough token count (3.2 characters per token is conservative for code and logs)."""
    chars = 0
    for message in messages:
        chars += len(message.get("content") or "") + 16
        if message.get("tool_calls"):
            chars += len(json.dumps(message["tool_calls"], ensure_ascii=False))
    return int(chars / 3.2)


def elide_history(messages: list[dict[str, Any]], prompt_length: int, keep_recent_turns: int) -> int:
    """Replace the content of tool messages older than the last `keep_recent_turns` assistant turns with a
    stub. Changes `messages` in place; returns how many outputs were elided."""
    assistant_turns = [i for i, m in enumerate(messages) if m.get("role") == "assistant" and i >= prompt_length]
    if len(assistant_turns) <= keep_recent_turns:
        return 0
    cutoff = assistant_turns[-keep_recent_turns] if keep_recent_turns > 0 else len(messages)
    elided = 0
    for i in range(prompt_length, cutoff):
        message = messages[i]
        content = message.get("content") or ""
        if message.get("role") == "tool" and not content.startswith(ELIDED[:20]) and len(content) > 200:
            first = content.split("\n", 1)[0][:120]
            message["content"] = ELIDED.format(chars=len(content)) + f"; it began: {first!r}]"
            elided += 1
    return elided
