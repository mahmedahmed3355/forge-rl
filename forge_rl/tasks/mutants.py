"""Mutants: wrong solutions and known exploits a task's tests must keep catching.

A task can keep scripts in `solution/mutants/*.sh`. Each one is run like the reference solution (as the
agent user, with the whole solution folder at /solution, so it can call `solve.sh` or a step and then
break something), graded, and compared with what its header says it must fail:

    # forge-mutant: must-fail batching          (milestones that must not pass; several: "a b" or "a, b")
    # forge-mutant: max-reward 0                (the reward may be at most this)

Without a header the mutant must simply not pass (reward below 1). A mutant that does better than its
header allows *survived*: the tests do not catch that mistake or that trick, and `forge audit` calls the
task weak. Every time an exploit is found (by a person, a probe or a trajectory), save it as a mutant:
then it can never come back unnoticed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .model import Task

_HEADER = re.compile(r"^\s*#\s*forge-mutant:\s*(must-fail|max-reward)\s*[=:]?\s*(.*?)\s*$")
PASSED = 1.0 - 1e-9


@dataclass
class Expectation:
    must_fail: list[str] = field(default_factory=list)
    max_reward: float | None = None
    problems: list[str] = field(default_factory=list)

    def describe(self) -> str:
        parts = []
        if self.must_fail:
            parts.append("must fail " + ", ".join(self.must_fail))
        if self.max_reward is not None:
            parts.append(f"reward at most {self.max_reward:g}")
        return "; ".join(parts) or "must not pass"


def name_of(path: Path) -> str:
    return path.stem


def expectation(path: Path, task: Task) -> Expectation:
    """Read the header (the first 30 lines)."""
    found = Expectation()
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:30]
    except OSError as exc:
        found.problems.append(f"cannot read: {exc}")
        return found
    for line in lines:
        match = _HEADER.match(line)
        if not match:
            continue
        key, value = match.groups()
        if key == "must-fail":
            names = [n for n in re.split(r"[\s,]+", value.strip("[]\"' ")) if n]
            names = [n.strip("\"'") for n in names]
            unknown = [n for n in names if n not in task.milestones]
            if not task.milestones:
                found.problems.append("must-fail names milestones, but the task has none: use max-reward")
            elif unknown:
                found.problems.append(f"must-fail names unknown milestone(s) {', '.join(unknown)}")
            found.must_fail += [n for n in names if n in task.milestones and n not in found.must_fail]
        else:
            try:
                found.max_reward = float(value)
            except ValueError:
                found.problems.append(f"max-reward must be a number, not {value!r}")
    if found.must_fail and set(found.must_fail) & set(task.done_milestones):
        found.problems.append("must-fail names a milestone this variant starts with")
    return found


def survived(expect: Expectation, reward: float, milestones: dict[str, float]) -> list[str]:
    """What the mutant got away with; empty when the tests caught it."""
    escaped = [f"passes {m}" for m in expect.must_fail if milestones.get(m, 0.0) >= PASSED]
    if expect.max_reward is not None and reward > expect.max_reward + 1e-9:
        escaped.append(f"reward {reward:.2f} > {expect.max_reward:g}")
    if not expect.must_fail and expect.max_reward is None and reward >= PASSED:
        escaped.append("passes")
    return escaped


def checks(task: Task) -> list[tuple[str, str]]:
    """(mutant, problem) for every header that cannot be checked as written."""
    return [(name_of(p), problem) for p in task.mutants for problem in expectation(p, task).problems]
