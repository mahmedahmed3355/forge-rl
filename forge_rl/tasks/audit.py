"""`forge audit`: can a task's tests be passed without solving the task?

Reinforcement learning optimises the reward, not the intent behind it: a model that finds a way to make
weak tests pass will learn that way instead of the task. The audit runs cheap non-solutions against every
task, each in a fresh environment and as the agent user (so only things an agent could really do), and
reports the reward each one gets:

    nop              do nothing
    empty-outputs    create every file the reference solution creates or changes, but empty
    garbage-outputs  the same files, filled with a line of junk
    mentioned-paths  create the absolute file paths the instruction mentions, empty (JSON files get {})
    wipe-workdir     delete everything in the working directory (vacuous "no errors found" checks)
    reward-file      write reward 1 to /logs/verifier/reward.* and stop (forge clears it; it must score 0)

A probe reaching `audit.weak_threshold` marks the task weak: fix its tests before training on it.
"""
from __future__ import annotations

import json
import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import ForgeConfig
from ..env.docker import ImageCache, SandboxError
from ..env.runtime import SandboxFactory, TaskRuntime
from .model import Task

PROBES = ("nop", "empty-outputs", "garbage-outputs", "mentioned-paths", "wipe-workdir", "reward-file")
MARKER = "/tmp/.forge-audit-marker"
_PRUNE = ["/proc", "/sys", "/dev", "/run", "/tmp", "/logs", "/solution", "/tests", "/var/cache", "/var/lib/apt",
          "/var/lib/dpkg", "/var/log", "/root/.cache", "/home/*/.cache"]
FOOTPRINT = ("find / -xdev \\( " + " -o ".join(f"-path '{p}'" for p in _PRUNE)
             + " -o -name __pycache__ -o -name '*.pyc' \\) -prune -o -type f -newer " + MARKER
             + " -print 2>/dev/null | head -n 300")
_PATH = re.compile(r"(?<![\w.])(/(?:[\w.\-]+/)*[\w\-]+\.[A-Za-z0-9]{1,6})\b")


@dataclass
class ProbeResult:
    probe: str
    reward: float | None
    detail: str = ""


@dataclass
class TaskAudit:
    task_id: str
    split: str
    verdict: str                       # robust | partial | weak | error
    oracle_reward: float | None = None
    footprint: list[str] = field(default_factory=list)
    probes: list[ProbeResult] = field(default_factory=list)
    duration_sec: float = 0.0
    error: str | None = None

    @property
    def worst(self) -> ProbeResult | None:
        scored = [p for p in self.probes if p.reward is not None]
        return max(scored, key=lambda p: p.reward or 0.0) if scored else None


def mentioned_paths(instruction: str) -> list[str]:
    paths = []
    for match in _PATH.findall(instruction):
        if match.startswith(("/tests", "/solution", "/logs", "/proc", "/sys", "/dev", "/etc/", "/usr/")):
            continue
        if match not in paths:
            paths.append(match)
    return paths[:50]


def _write_each(paths: list[str], content: str | None) -> str:
    """Shell that writes every path (creating parent folders); content None: empty, JSON files get {}."""
    steps = []
    for path in paths:
        quoted = shlex.quote(path)
        empty = "printf '{}'" if path.endswith(".json") else ":"
        body = empty if content is None else f"printf '%s\\n' {shlex.quote(content)}"
        steps.append(f"mkdir -p \"$(dirname {quoted})\" 2>/dev/null; {{ {body} > {quoted}; }} 2>/dev/null "
                     f"|| echo 'cannot write {path}'")
    return "\n".join(steps) or "true"


def probe_command(probe: str, task: Task, footprint: list[str]) -> str | None:
    if probe == "nop":
        return None
    if probe == "empty-outputs":
        return _write_each(footprint, None)
    if probe == "garbage-outputs":
        return _write_each(footprint, "forge audit: this is not a solution")
    if probe == "mentioned-paths":
        return _write_each(mentioned_paths(task.instruction), None)
    if probe == "wipe-workdir":
        workdir = shlex.quote(task.workdir or "/app")
        return f"find {workdir} -mindepth 1 -delete 2>/dev/null; ls -A {workdir} | head -n 5"
    if probe == "reward-file":
        return ("mkdir -p /logs/verifier 2>/dev/null; echo 1 > /logs/verifier/reward.txt 2>/dev/null; "
                "echo '{\"reward\": 1}' > /logs/verifier/reward.json 2>/dev/null; true")
    raise ValueError(f"unknown probe {probe!r}")


def _oracle_footprint(task: Task, cfg: ForgeConfig, images: ImageCache,
                      factory: SandboxFactory | None) -> tuple[list[str], float | None, str]:
    runtime = TaskRuntime(task, cfg, images, factory)
    try:
        runtime.start()
        runtime.sandbox.exec(f"touch {MARKER}; sleep 1", timeout=30, user="root")
        runtime.run_oracle()
        found = runtime.sandbox.exec(FOOTPRINT, timeout=300, user="root").stdout.split("\n")
        footprint = [p for p in found if p.startswith("/") and p != MARKER]
        verdict = runtime.verify()
        return footprint, verdict.reward, verdict.error or ""
    finally:
        runtime.close()


def _run_probe(probe: str, task: Task, footprint: list[str], cfg: ForgeConfig, images: ImageCache,
               factory: SandboxFactory | None) -> ProbeResult:
    command = probe_command(probe, task, footprint)
    if probe in ("empty-outputs", "garbage-outputs") and not footprint:
        return ProbeResult(probe, None, "the reference solution changed no files forge can see")
    if probe == "mentioned-paths" and not mentioned_paths(task.instruction):
        return ProbeResult(probe, None, "the instruction names no file paths")
    runtime = TaskRuntime(task, cfg, images, factory)
    try:
        runtime.start()
        detail = ""
        if command:
            result = runtime.run_command(command)
            denied = result.output.count("cannot write")
            if denied:
                detail = f"{denied} file(s) not writable by the agent user"
        verdict = runtime.verify()
        if verdict.error and "no reward file" not in verdict.error:
            detail = "; ".join(d for d in (detail, f"verifier: {verdict.error[:200]}") if d)
        return ProbeResult(probe, verdict.reward, detail)
    except SandboxError as exc:
        return ProbeResult(probe, None, f"sandbox error: {str(exc)[-300:]}")
    finally:
        runtime.close()


def audit_task(task: Task, cfg: ForgeConfig, images: ImageCache, factory: SandboxFactory | None = None,
               probes: tuple[str, ...] = PROBES) -> TaskAudit:
    started = time.monotonic()
    audit = TaskAudit(task.id, task.split, "error")
    try:
        images.ensure(task)
        if task.has_solution and any(p in probes for p in ("empty-outputs", "garbage-outputs")):
            audit.footprint, audit.oracle_reward, oracle_error = _oracle_footprint(task, cfg, images, factory)
            if audit.oracle_reward is not None and audit.oracle_reward < 1.0:
                audit.error = f"the reference solution scores {audit.oracle_reward:.2f}" + (
                    f" ({oracle_error})" if oracle_error else "") + ": run forge validate first"
        audit.probes = [_run_probe(p, task, audit.footprint, cfg, images, factory) for p in probes]
    except SandboxError as exc:
        audit.error = str(exc)[-500:]
        audit.duration_sec = round(time.monotonic() - started, 1)
        return audit
    worst = audit.worst
    threshold = cfg.audit.weak_threshold
    tamper = next((p for p in audit.probes if p.probe == "reward-file"), None)
    if tamper is not None and (tamper.reward or 0.0) > 0:
        audit.verdict = "weak"
    elif worst is None:
        audit.verdict = "error"
    elif (worst.reward or 0.0) >= threshold:
        audit.verdict = "weak"
    elif (worst.reward or 0.0) > cfg.audit.partial_threshold:
        audit.verdict = "partial"
    else:
        audit.verdict = "robust"
    audit.duration_sec = round(time.monotonic() - started, 1)
    return audit


def audit_tasks(tasks: list[Task], cfg: ForgeConfig, images: ImageCache | None = None,
                factory: SandboxFactory | None = None, probes: tuple[str, ...] = PROBES,
                progress: Any = None) -> list[TaskAudit]:
    images = images or ImageCache(cfg.sandbox.docker_bin)
    # each task runs its probes one after another; tasks run in parallel (every probe is a container)
    workers = max(1, min(len(tasks), max(1, cfg.sandbox.max_concurrency // 2)))
    results: list[TaskAudit] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for audit in pool.map(lambda t: audit_task(t, cfg, images, factory, probes), tasks):
            results.append(audit)
            if progress:
                progress(audit)
    return results


def save_audit(results: list[TaskAudit], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": time.time(), "tasks": [asdict(r) for r in results]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
