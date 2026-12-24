"""Getting tasks into a project: scaffold one, pull many, look at what you have.

* `scaffold_task`  - a new Harbor task folder with every file in place and TODOs to fill in.
* `pull_tasks`     - copy Harbor tasks from a folder or a git repository into tasks/train and tasks/test,
                     with a split that is stable (the same task always lands in the same split), stratified
                     by category, and recorded in tasks/SOURCES.json.
* `task_stats`     - counts per split, category, difficulty and validation status.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .loader import TaskFormatError, load_split, load_task

SOURCES_FILE = "SOURCES.json"
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class TaskToolError(ValueError):
    pass


# ----------------------------------------------------------------- new task
TASK_TOML = '''schema_version = "1.4"

[task]
name = "{name}"
description = "TODO: one sentence about what this task checks."
keywords = []

[metadata]
category = "{category}"
difficulty = "{difficulty}"       # easy | medium | hard

[agent]
user = "1000"                     # never run the agent as root
timeout_sec = 600.0

[verifier]
timeout_sec = 120.0
user = "root"

[environment]
cpus = 1
memory_mb = 2048
network_mode = "no-network"       # no-network | public
workdir = "/app"
'''

INSTRUCTION = """TODO: describe the task exactly as the agent should read it.

Say what must exist at the end (files, outputs, a running service) and where, but not how to do it.
The tests in tests/test.sh must check exactly what this text asks for, nothing more.
"""

DOCKERFILE = """FROM ubuntu:24.04
WORKDIR /app
# TODO: install what the task needs and copy its starting files, e.g.
# RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
# COPY files/ /app/
RUN chown -R 1000:1000 /app
"""

TEST_SH = """#!/bin/bash
# Verifier: runs after the agent, as root, with this folder copied to /tests.
# Write a reward between 0 and 1 to /logs/verifier/reward.txt (partial credit is welcome).
# Never trust the agent's own claims: check the result itself.
set -u
score=0
# TODO: replace with real checks, e.g.
# if [ -f /app/answer.txt ] && [ "$(cat /app/answer.txt)" = "42" ]; then score=1; fi
echo "$score" > /logs/verifier/reward.txt
"""

SOLVE_SH = """#!/bin/bash
# Reference solution: `forge validate` runs it and expects the tests to give reward 1.
set -euo pipefail
# TODO: solve the task, e.g.
# echo 42 > /app/answer.txt
"""


def scaffold_task(root: Path, name: str, *, category: str = "general", difficulty: str = "medium") -> Path:
    if not _NAME.match(name):
        raise TaskToolError(f"task name {name!r}: use lower-case letters, digits, '.', '_' and '-'")
    target = root / name
    if target.exists():
        raise TaskToolError(f"{target} already exists")
    for sub in ("environment", "tests", "solution"):
        (target / sub).mkdir(parents=True)
    (target / "task.toml").write_text(TASK_TOML.format(name=name, category=category, difficulty=difficulty),
                                      encoding="utf-8")
    (target / "instruction.md").write_text(INSTRUCTION, encoding="utf-8")
    (target / "environment" / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    for rel, text in (("tests/test.sh", TEST_SH), ("solution/solve.sh", SOLVE_SH)):
        path = target / rel
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)
    return target


# ---------------------------------------------------------------- pull tasks
@dataclass
class PullResult:
    added: dict[str, list[str]] = field(default_factory=lambda: {"train": [], "test": []})
    skipped: list[tuple[str, str]] = field(default_factory=list)      # (task, reason)
    unreadable: list[tuple[str, str]] = field(default_factory=list)   # (path, reason)
    notes: list[tuple[str, str]] = field(default_factory=list)        # (task, note) for tasks that were added
    source: str = ""
    ref: str | None = None


def is_git_url(source: str) -> bool:
    return source.startswith(("http://", "https://", "git@", "ssh://", "file://")) or source.endswith(".git")


def _clone(url: str, ref: str | None, dest: Path) -> str | None:
    command = ["git", "clone", "--depth", "1", "--quiet"]
    if ref:
        command += ["--branch", ref]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run([*command, url, str(dest)], capture_output=True, text=True, timeout=900, env=env)
    if proc.returncode != 0:
        raise TaskToolError(f"git clone failed: {proc.stderr.strip()[-500:]}")
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True)
    return head.stdout.strip() or None


def find_task_dirs(root: Path) -> list[Path]:
    """Folders with a task.toml (or a legacy task.yaml), outermost only."""
    found: list[Path] = []
    for manifest in sorted([*root.rglob("task.toml"), *root.rglob("task.yaml")]):
        folder = manifest.parent
        if any(part.startswith(".") for part in folder.relative_to(root).parts):
            continue
        if any(folder != f and f in folder.parents for f in found) or folder in found:
            continue
        found.append(folder)
    return found


def assign_splits(items: list[tuple[str, str]], test_fraction: float, seed: int) -> dict[str, str]:
    """(name, category) pairs -> name -> "train" | "test".

    round(test_fraction * N) tasks go to test (at least one when there are two or more), shared out
    over categories in proportion to their size (largest remainder), and chosen inside a category by
    a hash of (seed, name), so the split is reproducible and does not depend on the order of the files.
    """
    if test_fraction <= 0 or not items:
        return {name: "train" for name, _ in items}
    if test_fraction >= 1:
        return {name: "test" for name, _ in items}
    groups: dict[str, list[str]] = {}
    for name, category in items:
        groups.setdefault(category, []).append(name)
    total = len(items)
    n_test = max(1 if total >= 2 else 0, round(test_fraction * total))
    exact = {c: test_fraction * len(m) for c, m in groups.items()}
    quota = {c: int(v) for c, v in exact.items()}
    leftovers = sorted(groups, key=lambda c: (-(exact[c] - quota[c]), hashlib.sha256(f"{seed}:{c}".encode()).hexdigest()))
    for category in leftovers:
        if sum(quota.values()) >= n_test:
            break
        if quota[category] < len(groups[category]):
            quota[category] += 1
    out: dict[str, str] = {}
    for category, members in groups.items():
        order = sorted(members, key=lambda m: hashlib.sha256(f"{seed}:{m}".encode()).hexdigest())
        for i, name in enumerate(order):
            out[name] = "test" if i < quota[category] else "train"
    return out


def _safe_copy(src: Path, dst: Path) -> list[str]:
    """Copy a task folder; drop symlinks that point outside it. Returns the dropped paths."""
    dropped: list[str] = []
    root = src.resolve()

    def ignore(directory: str, names: list[str]) -> list[str]:
        skip = []
        for item in names:
            path = Path(directory) / item
            if item in (".git", "__pycache__"):
                skip.append(item)
            elif path.is_symlink():
                target = path.resolve()
                if root not in target.parents and target != root:
                    skip.append(item)
                    dropped.append(str(path.relative_to(src)))
        return skip

    shutil.copytree(src, dst, symlinks=True, ignore=ignore)
    return dropped


def pull_tasks(source: str, tasks_root: Path, *, split: str = "auto", test_fraction: float = 0.2, seed: int = 0,
               subdir: str | None = None, ref: str | None = None, include: list[str] | None = None,
               categories: list[str] | None = None, limit: int | None = None, overwrite: bool = False,
               dry_run: bool = False) -> PullResult:
    if split not in ("auto", "train", "test"):
        raise TaskToolError("split must be auto, train or test")
    result = PullResult(source=source, ref=ref)
    with tempfile.TemporaryDirectory(prefix="forge-pull-") as tmp:
        if is_git_url(source):
            base = Path(tmp) / "repo"
            result.ref = _clone(source, ref, base)
        else:
            base = Path(source).expanduser().resolve()
            if not base.is_dir():
                raise TaskToolError(f"{source} is neither a folder nor a git URL")
        root = (base / subdir) if subdir else base
        if not root.is_dir():
            raise TaskToolError(f"{subdir!r} not found in {source}")

        named: list[tuple[str, Path, Any]] = []
        seen: dict[str, Path] = {}
        for folder in find_task_dirs(root):
            try:
                task = load_task(folder, "train")
            except TaskFormatError as exc:
                result.unreadable.append((str(folder.relative_to(root)) or ".", str(exc)))
                continue
            if include and not any(Path(folder.name).match(p) or Path(task.id).match(p) for p in include):
                continue
            if categories and task.category not in categories:
                continue
            # forge identifies a task by its id (task.toml [task].name, else the folder name): one id, one task
            name = re.sub(r"[^A-Za-z0-9._-]", "-", task.id)
            if name in seen:
                result.skipped.append((str(folder.relative_to(root)),
                                       f"same task id {name!r} as {seen[name].relative_to(root)}"))
                continue
            seen[name] = folder
            named.append((name, folder, task))
        named.sort(key=lambda item: item[0])
        declared = [name for name, _, task in named if task.domains or task.milestones]
        if split == "auto" and declared:
            raise TaskToolError(
                f"{len(declared)} task(s) declare forge_domains or forge_milestones (e.g. {declared[0]}): their "
                "train/test split is part of the benchmark, and a random split would break it. Pull each split "
                "on its own: --path tasks/train --split train, then --path tasks/test --split test")
        if limit:
            named = named[:limit]

        planned = assign_splits([(name, task.category) for name, _, task in named], test_fraction, seed)
        existing = {s: _existing_ids(tasks_root / s, s) for s in ("train", "test")}
        provenance: list[dict[str, Any]] = []
        for name, folder, task in named:
            target_split = split if split != "auto" else planned[name]
            other = "test" if target_split == "train" else "train"
            if name in existing[other]:
                result.skipped.append((name, f"already in tasks/{other}; a task is never in both splits"))
                continue
            dest = tasks_root / target_split / name
            if name in existing[target_split] and not overwrite:
                result.skipped.append((name, f"already in tasks/{target_split} (use --overwrite to replace)"))
                continue
            result.added[target_split].append(name)
            if dry_run:
                continue
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dropped = _safe_copy(folder, dest)
            if dropped:
                result.notes.append((name, f"copied without symlinks that leave the task: {', '.join(dropped)}"))
            provenance.append({"task": name, "split": target_split, "source": source, "ref": result.ref,
                               "path": str(folder.relative_to(base)), "content_hash": task.content_hash,
                               "pulled_at": time.time()})
        if provenance:
            _record_sources(tasks_root, provenance)
    return result


def _existing_ids(directory: Path, split: str) -> set[str]:
    if not directory.is_dir():
        return set()
    tasks, _ = load_split(directory, split)
    return {p.name for p in directory.iterdir() if p.is_dir()} | {t.id for t in tasks}


def _record_sources(tasks_root: Path, entries: list[dict[str, Any]]) -> None:
    path = tasks_root / SOURCES_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    except json.JSONDecodeError:
        data = []
    keep = {(e["task"], e["split"]) for e in entries}
    data = [e for e in data if (e.get("task"), e.get("split")) not in keep] + entries
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------- stats
def task_stats(train_dir: Path, test_dir: Path, validation_report: Path | None = None) -> dict[str, Any]:
    status: dict[tuple[str, str], str] = {}
    if validation_report and validation_report.is_file():
        try:
            for item in json.loads(validation_report.read_text(encoding="utf-8")).get("tasks", []):
                status[(item["split"], item["task_id"])] = item["status"]
        except (OSError, ValueError, KeyError):
            pass
    out: dict[str, Any] = {}
    for split, directory in (("train", train_dir), ("test", test_dir)):
        tasks, errors = load_split(directory, split)
        timeouts = [t.agent_timeout_sec for t in tasks if t.agent_timeout_sec]
        out[split] = {
            "tasks": len(tasks), "unreadable": len(errors),
            "categories": dict(Counter(t.category for t in tasks).most_common()),
            "difficulty": dict(Counter(t.difficulty for t in tasks).most_common()),
            "network": dict(Counter(t.network for t in tasks)),
            "needs_gpu": sum(1 for t in tasks if t.gpus),
            "separate_verifier": sum(1 for t in tasks if t.verifier_mode == "separate"),
            "agent_timeout_sec_median": sorted(timeouts)[len(timeouts) // 2] if timeouts else None,
            "validation": dict(Counter(status.get((split, t.id), "not validated") for t in tasks)),
        }
    train_cats, test_cats = set(out["train"]["categories"]), set(out["test"]["categories"])
    out["test_only_categories"] = sorted(test_cats - train_cats)
    from .splits import describe, split_issues
    train_tasks, _ = load_split(train_dir, "train")
    test_tasks, _ = load_split(test_dir, "test")
    for split, tasks in (("train", train_tasks), ("test", test_tasks)):
        out[split].update(describe(tasks))
    out["split_issues"] = split_issues(train_tasks, test_tasks)
    from .mutants import coverage
    for split, tasks in (("train", train_tasks), ("test", test_tasks)):
        static = {t.id: coverage(t) for t in tasks if t.start_milestone is None}
        out[split]["mutants"] = sum(c["mutants"] for c in static.values())
        out[split]["tasks_without_mutants"] = sum(1 for c in static.values() if not c["mutants"])
        out[split]["milestones_without_mutants"] = sum(len(c["uncovered"]) for c in static.values())
    return out
