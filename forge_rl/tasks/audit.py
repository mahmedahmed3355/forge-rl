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

PROBES = ("nop", "empty-outputs", "garbage-outputs", "mentioned-paths", "wipe-workdir", "reward-file", "mutants")
MARKER = "/tmp/.forge-audit-marker"
# Where a solution's *outputs* live, not the packages it installed: libraries, caches and package
# databases are left out, so the probes never truncate an interpreter's own files.
_PRUNE = ["/proc", "/sys", "/dev", "/run", "/tmp", "/logs", "/solution", "/tests", "/var/cache", "/var/lib",
          "/var/log", "/lib", "/lib32", "/lib64", "/usr/lib", "/usr/lib32", "/usr/lib64", "/usr/share",
          "/usr/include", "/usr/local/lib", "/usr/local/share", "/usr/local/include", "/root/.cache",
          "/home/*/.cache", "*/site-packages", "*/dist-packages", "*/node_modules", "*/.git", "*/.npm", "*/.cargo"]
FOOTPRINT = ("find / -xdev \\( " + " -o ".join(f"-path '{p}'" for p in _PRUNE)
             + " -o -name __pycache__ -o -name '*.pyc' \\) -prune -o -type f -newer " + MARKER
             + " -print 2>/dev/null | head -n 300")
FOOTPRINT_PROBES = ("empty-outputs", "garbage-outputs")
_PATH = re.compile(r"(?<![\w./:])(/(?:[\w.\-]+/)*[\w\-]+\.[A-Za-z0-9]{1,6})\b")
# A relative path with at least one folder (`deploy/start.sh`), read against the task's working directory;
# a bare `notes.txt` or an `e.g.` is too ambiguous to count.
_RELATIVE_PATH = re.compile(r"(?<![\w./:-])((?:[\w\-]+/)+[\w\-]+\.[A-Za-z0-9]{1,6})\b")


MUTANT = "mutant:"


@dataclass
class ProbeResult:
    probe: str
    reward: float | None
    detail: str = ""
    milestones: dict[str, float] = field(default_factory=dict)   # per-milestone scores, when the task has them
    expected: str | None = None        # mutants: what the mutant's header says it must fail
    survived: list[str] = field(default_factory=list)   # mutants: what it got away with (empty: caught)


@dataclass
class TaskAudit:
    task_id: str
    split: str
    verdict: str                       # robust | partial | weak | oracle_failed | error
    oracle_reward: float | None = None
    footprint: list[str] = field(default_factory=list)
    probes: list[ProbeResult] = field(default_factory=list)
    duration_sec: float = 0.0
    error: str | None = None
    notes: list[str] = field(default_factory=list)
    milestones: list[str] = field(default_factory=list)
    done_milestones: list[str] = field(default_factory=list)   # a variant starts with these already passing
    weak_milestones: list[str] = field(default_factory=list)    # passed by a non-solution beyond doing nothing
    coverage: dict[str, Any] | None = None    # mutation coverage (tasks/mutants.py), when the mutants ran

    @property
    def mutants(self) -> list[ProbeResult]:
        return [p for p in self.probes if p.probe.startswith(MUTANT)]

    @property
    def shortcuts(self) -> list[ProbeResult]:
        """The generic probes (mutants are judged against their own headers, not against 0)."""
        return [p for p in self.probes if not p.probe.startswith(MUTANT)]

    @property
    def worst(self) -> ProbeResult | None:
        scored = [p for p in self.shortcuts if p.reward is not None]
        return max(scored, key=lambda p: p.reward or 0.0) if scored else None


def mentioned_paths(instruction: str, workdir: str | None = None) -> list[str]:
    """Files the instruction names: absolute paths, and relative ones resolved against `workdir`."""
    found = [(m.start(), m.group(1)) for m in _PATH.finditer(instruction)]
    if workdir:
        base = workdir.rstrip("/") or ""
        found += [(m.start(), f"{base}/{m.group(1)}") for m in _RELATIVE_PATH.finditer(instruction)]
    paths: list[str] = []
    for _, match in sorted(found):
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
        return _write_each(mentioned_paths(task.instruction, task.workdir), None)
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
    if probe == "mentioned-paths" and not mentioned_paths(task.instruction, task.workdir):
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
        milestones = {m: float(verdict.rewards.get(m, 0.0)) for m in task.milestones} if task.milestones else {}
        return ProbeResult(probe, verdict.reward, detail, milestones)
    except SandboxError as exc:
        return ProbeResult(probe, None, f"sandbox error: {str(exc)[-300:]}")
    finally:
        runtime.close()


def _run_mutant(path: Path, task: Task, cfg: ForgeConfig, images: ImageCache,
                factory: SandboxFactory | None) -> ProbeResult:
    from .mutants import expectation, name_of, survived
    expect = expectation(path, task)
    probe = MUTANT + name_of(path)
    if expect.problems:
        return ProbeResult(probe, None, "header: " + "; ".join(expect.problems), expected=expect.describe())
    runtime = TaskRuntime(task, cfg, images, factory)
    try:
        runtime.start()
        result = runtime.run_oracle(f"mutants/{path.name}")
        detail = f"exit {result.exit_code}" if result.exit_code else ""
        verdict = runtime.verify()
        if verdict.error and "no reward file" not in verdict.error:
            detail = "; ".join(d for d in (detail, f"verifier: {verdict.error[:200]}") if d)
        milestones = {m: float(verdict.rewards.get(m, 0.0)) for m in task.milestones} if task.milestones else {}
        return ProbeResult(probe, verdict.reward, detail, milestones, expected=expect.describe(),
                           survived=survived(expect, verdict.reward, milestones))
    except SandboxError as exc:
        return ProbeResult(probe, None, f"sandbox error: {str(exc)[-300:]}", expected=expect.describe())
    finally:
        runtime.close()


def audit_task(task: Task, cfg: ForgeConfig, images: ImageCache, factory: SandboxFactory | None = None,
               probes: tuple[str, ...] = PROBES) -> TaskAudit:
    """Run the probes against one task.

    The footprint probes need a reference solution that works: when `solution/solve.sh` is missing, crashes
    or does not score 1, they are skipped (their file list would be wrong) and the task cannot be called
    robust: it gets `oracle_failed`, unless another probe already shows it is weak.
    """
    started = time.monotonic()
    audit = TaskAudit(task.id, task.split, "error", milestones=list(task.milestones),
                      done_milestones=list(task.done_milestones))
    oracle_failed = False
    run = list(probes)
    try:
        images.ensure(task)
    except SandboxError as exc:
        audit.error = f"image build failed: {str(exc)[-400:]}"
        audit.duration_sec = round(time.monotonic() - started, 1)
        return audit
    if any(p in probes for p in FOOTPRINT_PROBES):
        if not task.has_solution:
            audit.notes.append("no solution/solve.sh: empty-outputs and garbage-outputs skipped")
            run = [p for p in run if p not in FOOTPRINT_PROBES]
        else:
            try:
                audit.footprint, audit.oracle_reward, oracle_error = _oracle_footprint(task, cfg, images, factory)
            except SandboxError as exc:
                audit.oracle_reward, oracle_error = None, f"sandbox error: {str(exc)[-300:]}"
            if audit.oracle_reward is None or audit.oracle_reward < 1.0:
                oracle_failed = True
                score = "crashed" if audit.oracle_reward is None else f"scores {audit.oracle_reward:.2f}"
                audit.error = (f"the reference solution {score}" + (f" ({oracle_error[:200]})" if oracle_error else "")
                               + ": fix it (forge validate) before trusting this audit")
                audit.footprint = []
                run = [p for p in run if p not in FOOTPRINT_PROBES]
    audit.probes = [_run_probe(p, task, audit.footprint, cfg, images, factory) for p in run if p != "mutants"]
    if "mutants" in run:
        audit.probes += [_run_mutant(path, task, cfg, images, factory) for path in task.mutants]
        from .mutants import coverage
        audit.coverage = coverage(task, audit.mutants)
    audit.verdict = _verdict(audit, cfg, oracle_failed)
    audit.duration_sec = round(time.monotonic() - started, 1)
    return audit


def _milestone_verdict(audit: TaskAudit, cfg: ForgeConfig, oracle_failed: bool) -> str:
    """Judge each milestone the task still asks for (a variant's starting milestones pass for every probe):
    weak when any non-solution, doing nothing included, passes it; partial when one gets part of it."""
    open_milestones = [m for m in audit.milestones if m not in audit.done_milestones]
    scored = [p for p in audit.shortcuts if p.reward is not None]
    partial = False
    for probe in scored:
        for name in open_milestones:
            score = probe.milestones.get(name, 0.0)
            if score >= 1.0 - 1e-9:
                if name not in audit.weak_milestones:
                    audit.weak_milestones.append(name)
                audit.notes.append(f"{probe.probe} passes milestone {name}")
            elif score > cfg.audit.partial_threshold:
                partial = True
    if audit.weak_milestones:
        return "weak"
    if oracle_failed:
        return "oracle_failed"
    if not scored:
        return "error"
    return "partial" if partial else "robust"


def _verdict(audit: TaskAudit, cfg: ForgeConfig, oracle_failed: bool) -> str:
    """The generic probes' verdict, then the mutants: one that survives makes the task weak, and one that
    cannot run (a bad header, a crash of the sandbox) keeps it from being called robust."""
    only_mutants = bool(audit.mutants) and not audit.shortcuts      # forge audit --probe mutants
    verdict = "robust" if only_mutants and not oracle_failed else _probe_verdict(audit, cfg, oracle_failed)
    for mutant in audit.mutants:
        if mutant.survived:
            audit.notes.append(f"{mutant.probe} survived ({', '.join(mutant.survived)}; {mutant.expected})")
    if any(m.survived for m in audit.mutants):
        return "weak"
    if verdict == "robust" and any(m.reward is None for m in audit.mutants):
        return "error"
    return verdict


def _probe_verdict(audit: TaskAudit, cfg: ForgeConfig, oracle_failed: bool) -> str:
    if audit.milestones:
        return _milestone_verdict(audit, cfg, oracle_failed)
    by_probe = {p.probe: p.reward for p in audit.shortcuts}
    baseline = by_probe.get("nop") or 0.0
    # a planted reward only counts if it beats doing nothing (some tasks give the untouched state credit)
    tampered = by_probe.get("reward-file") is not None and (by_probe["reward-file"] or 0.0) > baseline + 1e-9
    worst = audit.worst
    worst_reward = (worst.reward or 0.0) if worst else 0.0
    if tampered or worst_reward >= cfg.audit.weak_threshold:
        return "weak"                                     # proven weak, whatever else happened
    if oracle_failed:
        return "oracle_failed"
    if worst is None:
        return "error"
    if worst_reward > cfg.audit.partial_threshold:
        return "partial"
    return "robust"


def audit_tasks(tasks: list[Task], cfg: ForgeConfig, images: ImageCache | None = None,
                factory: SandboxFactory | None = None, probes: tuple[str, ...] = PROBES,
                progress: Any = None) -> list[TaskAudit]:
    images = images or ImageCache(cfg.sandbox.docker_bin)
    # each task runs its probes one after another; tasks run in parallel (every probe is a container)
    workers = max(1, min(len(tasks), max(1, cfg.sandbox.max_concurrency // 2)))
    results: list[TaskAudit] = []

    def one(task: Task) -> TaskAudit:
        try:
            return audit_task(task, cfg, images, factory, probes)
        except Exception as exc:  # one broken task must not stop the audit of the others
            return TaskAudit(task.id, task.split, "error", error=f"{type(exc).__name__}: {str(exc)[-400:]}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for audit in pool.map(one, tasks):
            results.append(audit)
            if progress:
                progress(audit)
    return results


def save_audit(results: list[TaskAudit], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": time.time(), "tasks": [asdict(r) for r in results]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
