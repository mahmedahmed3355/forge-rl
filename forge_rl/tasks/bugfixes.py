"""Bug-fix training tasks made from a training task's mutants (`forge tasks bugfixes`).

A mutant (`solution/mutants/*.sh`, see mutants.py) is a likely wrong solution: it runs the reference
solution, then breaks one thing, and its header names the milestones that must then fail:

    # forge-mutant: must-fail cache
    # forge-mutant: requirement invalidate the key when the order changes

Turned around, that is a debugging task: the finished project with exactly that mistake in it. Each mutant
with a must-fail header becomes one task next to the original:

    orders~stale-cache    the image is the reference solution with the stale-cache mutant applied; the
                          instruction is the original one after a bug report (the mutant's requirements)

The tests and the reference solution are the original ones, so the task is graded the same way: the bug
is fixed when every milestone passes again. Milestones before the first broken one already pass when the
agent starts (`done_milestones`, as for a variant), and `forge validate` checks that the untouched image
passes them and fails the broken ones, so a mutant that does not apply at build time is caught.

The mutant runs as the agent user while the image is built (after the seed command, when an episode
starts, for a seeded task), with the task's solution at /solution as `forge audit` runs it; the solution
and the mutant are deleted before the agent starts. Bug-fix tasks are made only from **training** tasks:
a test task's mutants describe its grader, and training on them would leak it.
"""
from __future__ import annotations

import re
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .model import Task
from .mutants import expectation, name_of
from .tools import TaskToolError
from .variants import _last_user

SEPARATOR = "~"
FOLDER = "_forge_bug"                 # inside environment/: the build context of the bug
IN_IMAGE = "/opt/forge-bug"           # where it lands in the image (deleted before the agent starts)
HIDDEN = ".forge-hidden"              # solve.sh / test.sh are renamed so environment/ never holds them
NAME = re.compile(r"^[A-Za-z0-9_.-]+$")

PREFACE = """# Bug report

This project was finished and worked, but a later change broke it: it no longer does everything the
specification below asks.{report}

Find the cause and fix it. Keep everything that still works: the tests check the whole specification
again, not only the part that broke.

---

"""


@dataclass
class BugfixResult:
    task_id: str
    created: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)       # already there (use overwrite)
    ignored: list[str] = field(default_factory=list)       # "mutant: why" (no must-fail header, ...)


def candidates(task: Task) -> tuple[list[tuple[Path, list[str], list[str]]], list[str]]:
    """(mutant, broken milestones, requirements) for every usable mutant, and "name: why" for the rest."""
    usable, ignored = [], []
    for path in task.mutants:
        expect = expectation(path, task)
        name = name_of(path)
        if expect.problems:
            ignored.append(f"{name}: {'; '.join(expect.problems)}")
        elif not expect.must_fail:
            ignored.append(f"{name}: no must-fail header (an exploit or a whole wrong solution, not one bug)")
        elif not NAME.match(name):
            ignored.append(f"{name}: the file name must be letters, digits, '.', '_' or '-'")
        else:
            usable.append((path, expect.must_fail, expect.requirements))
    return usable, ignored


def _instruction(original: str, requirements: list[str], hint: bool) -> str:
    report = ""
    if hint and requirements:
        report = "\n\nWhat was noticed: " + "; ".join(r.rstrip(".") for r in requirements) + "."
    return PREFACE.format(report=report) + original.lstrip()


def _manifest(text: str, task: Task, mutant: str, broken: list[str], seeded: bool) -> str:
    lines = [f'forge_bugfix_of = "{task.id}"', f'forge_mutant = "{mutant}"',
             "forge_broken_milestones = [" + ", ".join(f'"{m}"' for m in broken) + "]"]
    if seeded:
        lines.append(f'forge_start_steps = "{IN_IMAGE}"')
    text = re.sub(r'(?m)^(\s*name\s*=\s*")([^"]*)(")',
                  lambda m: f"{m.group(1)}{m.group(2)}{SEPARATOR}{mutant}{m.group(3)}", text, count=1)
    text = re.sub(r"(?m)^\s*forge_(bugfix_of|mutant|broken_milestones|start_steps|variant_of|start_milestone)"
                  r"\s*=.*\n?", "", text)
    header = r"(?m)^[ \t]*\[metadata\][ \t]*(#.*)?$"
    if re.search(header, text):
        return re.sub(header, lambda m: m.group(0) + "\n" + "\n".join(lines), text, count=1)
    return text.rstrip("\n") + "\n\n[metadata]\n" + "\n".join(lines) + "\n"


def expose_script() -> str:
    """Run as root: put the solution at /solution (as forge audit does) with its hidden names restored."""
    return "\n".join([
        "set -e",
        "rm -rf /solution && mkdir -p /solution",
        f"cp -a {IN_IMAGE}/solution/. /solution/",
        f"find /solution -name '*{HIDDEN}' -exec sh -c 'mv \"$1\" \"${{1%{HIDDEN}}}\"' _ {{}} \\;",
        "chmod -R a+rX /solution",
        "",
    ])


def _step(task: Task, script: str) -> str:
    """Run the mutant as forge audit does: with the solution's environment variables, from /solution."""
    exports = [f"export {k}={shlex.quote(str(v))}" for k, v in sorted((task.solution_env or {}).items())]
    return "\n".join(["set -e", *exports, f"bash /solution/mutants/{shlex.quote(script)}", ""])


def _build_lines(task: Task, mutant: str) -> str:
    agent = task.agent_user or "root"
    return "\n".join([
        "",
        f"# forge tasks bugfixes: the reference solution with the mutant {mutant!r} applied; both are deleted",
        "USER root",
        f"COPY {FOLDER}/ {IN_IMAGE}/",
        f"RUN chmod -R a+rX {IN_IMAGE} && bash {IN_IMAGE}/expose.sh",
        f"USER {agent}",
        f'RUN set -e; for step in {IN_IMAGE}/steps/*.sh; do bash "$step"; done',
        "USER root",
        f"RUN rm -rf {IN_IMAGE} /solution",
        "",
    ])


def _seeded_lines(mutant: str) -> str:
    return "\n".join([
        "",
        f"# forge tasks bugfixes: the mutant {mutant!r} is applied when the episode starts, after the seed",
        "# command (forge_start_steps); it and the solution are deleted before the agent starts",
        "USER root",
        f"COPY {FOLDER}/ {IN_IMAGE}/",
        f"RUN chmod -R a+rX {IN_IMAGE}",
        "",
    ])


def _ignore(task: Task):
    solution = str(task.solution_dir)
    common = shutil.ignore_patterns(".forge", "__pycache__")

    def ignore(folder: str, names: list[str]) -> set[str]:
        skip = set(common(folder, names))
        if folder == solution and "mutants" in names:
            skip.add("mutants")
        return skip
    return ignore


def make_bugfixes(task: Task, out_dir: Path, *, hint: bool = True, mutants: list[str] | None = None,
                  overwrite: bool = False, dry_run: bool = False) -> BugfixResult:
    """Write one bug-fix task per usable mutant of a training task into out_dir (usually tasks/train)."""
    if task.split != "train":
        raise TaskToolError(f"{task.id}: bug-fix tasks are made only from training tasks (a test task's "
                            "mutants describe its grader)")
    if task.generated:
        raise TaskToolError(f"{task.id} was itself made by forge (a variant or a bug-fix task)")
    if not task.milestones:
        raise TaskToolError(f"{task.id}: needs forge_milestones (the mutants' must-fail headers name them)")
    if not task.has_solution:
        raise TaskToolError(f"{task.id}: no solution/solve.sh for the mutants to start from")
    if task.dockerfile_dir is None and not task.docker_image:
        raise TaskToolError(f"{task.id}: no environment/Dockerfile or docker_image to build on")
    usable, ignored = candidates(task)
    result = BugfixResult(task.id, ignored=ignored)
    if mutants is not None:
        unknown = sorted(set(mutants) - {name_of(p) for p in task.mutants})
        if unknown:
            raise TaskToolError(f"{task.id}: no mutant named {', '.join(unknown)}")
        usable = [u for u in usable if name_of(u[0]) in mutants]
    for path, broken, requirements in usable:
        mutant = name_of(path)
        name = f"{task.path.name}{SEPARATOR}{mutant}"
        target = out_dir / name
        if target.exists() and not overwrite:
            result.skipped.append(name)
            continue
        result.created.append(name)
        if dry_run:
            continue
        if target.exists():
            shutil.rmtree(target)
        # The task keeps the original tests and solution; the other mutants stay out (their headers belong to
        # the original task, and a bug-fix task has no mutants of its own).
        shutil.copytree(task.path, target, symlinks=True, ignore=_ignore(task))
        environment = target / "environment"
        environment.mkdir(exist_ok=True)
        bug = environment / FOLDER
        if bug.exists():
            shutil.rmtree(bug)
        shutil.copytree(task.solution_dir, bug / "solution", symlinks=False,
                        ignore=shutil.ignore_patterns("__pycache__"))
        for leaked in [*bug.rglob("solve.sh"), *bug.rglob("test.sh")]:
            leaked.rename(leaked.with_name(leaked.name + HIDDEN))
        (bug / "expose.sh").write_text(expose_script(), encoding="utf-8")
        (bug / "steps").mkdir()
        (bug / "steps" / f"01-{mutant}.sh").write_text(_step(task, path.name), encoding="utf-8")
        dockerfile = environment / "Dockerfile"
        base = dockerfile.read_text(encoding="utf-8") if dockerfile.is_file() else f"FROM {task.docker_image}\n"
        restore = _last_user(base)
        lines = _seeded_lines(mutant) if task.seed_command else _build_lines(task, mutant)
        dockerfile.write_text(base.rstrip("\n") + "\n" + lines + (f"USER {restore}\n" if restore else ""),
                              encoding="utf-8")
        instruction = target / "instruction.md"
        instruction.write_text(_instruction(instruction.read_text(encoding="utf-8"), requirements, hint),
                               encoding="utf-8")
        manifest = target / "task.toml"
        manifest.write_text(_manifest(manifest.read_text(encoding="utf-8"), task, mutant, broken,
                                      bool(task.seed_command)), encoding="utf-8")
    return result
