"""`forge validate --harbor`: check that Harbor itself reads and runs a task the way forge does.

* read: Harbor's task model and forge's loader agree on timeouts, users, working directory, network,
  memory, verifier mode and artifacts;
* lint: Harbor's linter finds nothing but the rules in `validation.harbor_allow_lint`;
* run (`--harbor-run`): Harbor's own harness gives its `oracle` agent 1 and its `nop` agent 0 on every
  milestone the task still asks for (the reward, for tasks without milestones).

Anyone can then run their own Harbor agent on the tasks and get the scores forge would give. Needs the
`harbor` package (pip install "terminal-forge-rl[harbor]"); the run also needs Docker.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .model import Task
from .validate import FAIL, PASS, Check

PASSED = 1.0 - 1e-9


class HarborMissing(RuntimeError):
    pass


def _harbor() -> tuple[Any, Any]:
    try:
        from harbor import lint
        from harbor.models.task.task import Task as HarborTask
    except ImportError as exc:
        raise HarborMissing("forge validate --harbor needs Harbor: pip install harbor") from exc
    return lint, HarborTask


def read_and_lint(task: Task, allowed: set[str]) -> list[Check]:
    lint, HarborTask = _harbor()
    try:
        theirs = HarborTask(task.path).config
    except Exception as exc:  # Harbor refuses the task: say why
        return [Check("harbor", FAIL, f"Harbor cannot read the task: {type(exc).__name__}: {str(exc)[:300]}")]
    mode = theirs.verifier.environment_mode
    pairs = {
        "agent timeout": (task.agent_timeout_sec, theirs.agent.timeout_sec),
        "verifier timeout": (task.verifier_timeout_sec, theirs.verifier.timeout_sec),
        "agent user": (task.agent_user, None if theirs.agent.user is None else str(theirs.agent.user)),
        "workdir": (task.workdir, theirs.environment.workdir),
        "network": (task.network, theirs.environment.network_mode.value),
        "memory": (task.memory_mb, theirs.environment.memory_mb),
        "verifier mode": (task.verifier_mode, mode.value if mode else "shared"),
        "artifacts": (list(task.artifacts), [a if isinstance(a, str) else a.source for a in theirs.artifacts]),
    }
    checks = [Check("harbor", FAIL, f"forge and Harbor read the {name} differently: {ours!r} / {other!r}")
              for name, (ours, other) in pairs.items() if ours != other]
    findings = [f for f in lint.lint_task(task.path) if str(getattr(f.rule, "value", f.rule)) not in allowed]
    checks += [Check("harbor-lint", FAIL, f"{getattr(f.rule, 'value', f.rule)}: {f.message}") for f in findings]
    if not checks:
        checks.append(Check("harbor", PASS, "Harbor reads and lints the task like forge"
                            + (f" (allowed: {', '.join(sorted(allowed))})" if allowed else "")))
    return checks


def run_agent(task: Task, agent: str, harbor_bin: str = "harbor", timeout: float | None = None) -> dict[str, Any]:
    """The rewards Harbor's verifier recorded for one trial of a built-in Harbor agent."""
    with tempfile.TemporaryDirectory(prefix=f"forge-harbor-{agent}-") as jobs:
        command = [harbor_bin, "run", "-p", str(task.path), "-a", agent, "-o", jobs, "-y", "-q", "-n", "1"]
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        trials = []
        for path in Path(jobs).rglob("result.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if isinstance(data, dict) and "verifier_result" in data:
                trials.append(data)
        if not trials:
            raise RuntimeError(f"harbor run -a {agent} left no trial result (exit {done.returncode}): "
                               f"{_last_error(done.stderr or done.stdout)}")
        trial = trials[0]
        if trial.get("exception_info"):
            raise RuntimeError(f"harbor run -a {agent}: {json.dumps(trial['exception_info'])[:600]}")
        return dict((trial.get("verifier_result") or {}).get("rewards") or {})


def _last_error(text: str) -> str:
    """Harbor prints errors in a rich box: the last `SomeError: message`, without the frame."""
    flat = re.sub(r"\s+", " ", re.sub(r"[│╭╮╰╯─┃━]", " ", text))
    found = re.findall(r"\b\w*(?:Error|Exception): .*?(?= \w*(?:Error|Exception): |$)", flat)
    return (found[-1] if found else flat[-600:]).strip()[:600]


def run_checks(task: Task, harbor_bin: str = "harbor") -> list[Check]:
    """oracle 1 and nop 0 on every open milestone (or on the reward), through Harbor's harness."""
    if shutil.which(harbor_bin) is None:
        raise HarborMissing("forge validate --harbor-run needs the harbor command: pip install harbor")
    names = [m for m in task.milestones if m not in task.done_milestones] or ["reward"]
    timeout = (task.agent_timeout_sec or 1800) + (task.verifier_timeout_sec or 600) + 1800
    checks = []
    for agent, passes in (("oracle", True), ("nop", False)):
        if agent == "oracle" and not task.has_solution:
            continue
        try:
            rewards = run_agent(task, agent, harbor_bin, timeout)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            checks.append(Check("harbor-run", FAIL, str(exc)[:600]))
            continue
        scores = {n: float(rewards.get(n, 0.0)) for n in names}
        wrong = [n for n, s in scores.items() if (s >= PASSED) != passes]
        shown = ", ".join(f"{n} {s:g}" for n, s in scores.items())
        if wrong:
            checks.append(Check("harbor-run", FAIL, f"Harbor's {agent} agent: {shown} (expected "
                                f"{'1' if passes else '0'} on {', '.join(wrong)})"))
        else:
            checks.append(Check("harbor-run", PASS, f"Harbor's {agent} agent: {shown}"))
    return checks
