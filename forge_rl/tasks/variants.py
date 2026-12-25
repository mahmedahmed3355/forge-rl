"""Training variants that start at a later milestone (`forge tasks variants`).

A task with `[metadata] forge_milestones = ["api", "cache", "deploy"]` and one solution step per milestone
(`solution/steps/01-api.sh`, `02-cache.sh`, `03-deploy.sh`) gets one variant per later milestone:

    orders-api@cache    steps 01 run while the image is built: the agent starts with api done
    orders-api@deploy   steps 01 and 02 run: the agent starts with api and cache done

Each variant is an ordinary Harbor task (same instruction, tests and full solution); its task.toml gains
`forge_variant_of` and `forge_start_milestone`, which `forge validate` uses to check that the untouched
image already passes the earlier milestones. Variants are made only from training tasks: a model that
trained on part of a test task has seen it.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .model import Task
from .tools import TaskToolError

STEP = re.compile(r"^(\d{2})-([A-Za-z0-9_-]+)\.sh$")
STEPS_FOLDER = "_forge_steps"          # inside environment/: the build context of the variant's image
SEPARATOR = "@"


@dataclass
class VariantResult:
    task_id: str
    created: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)     # already there (use overwrite)


def solution_steps(task: Task) -> list[Path]:
    """The step scripts, checked against forge_milestones: one per milestone, numbered in order."""
    folder = task.solution_dir / "steps"
    if not folder.is_dir():
        raise TaskToolError(f"{task.id}: no solution/steps/ (one script per milestone)")
    steps = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix == ".sh")
    parsed = [STEP.match(p.name) for p in steps]
    if any(m is None for m in parsed):
        raise TaskToolError(f"{task.id}: solution/steps files must be named NN-<milestone>.sh")
    names = [m.group(2) for m in parsed if m]
    if names != list(task.milestones):
        raise TaskToolError(f"{task.id}: solution/steps {names} must match forge_milestones "
                            f"{list(task.milestones)} in order")
    if [int(m.group(1)) for m in parsed if m] != list(range(1, len(steps) + 1)):
        raise TaskToolError(f"{task.id}: solution/steps must be numbered 01, 02, ... without gaps")
    return steps


def _last_user(dockerfile: str) -> str | None:
    users = re.findall(r"^\s*USER\s+(\S+)", dockerfile, flags=re.IGNORECASE | re.MULTILINE)
    return users[-1] if users else None


def _build_steps(task: Task, start: str, count: int) -> str:
    """Dockerfile lines that run the first `count` steps as the agent's user, then remove them."""
    agent = task.agent_user or "root"
    return "\n".join([
        "",
        f"# forge tasks variants: start at milestone {start!r} by running the first {count} solution step(s)",
        "USER root",
        f"COPY {STEPS_FOLDER}/ /tmp/forge-steps/",
        "RUN chmod -R a+rX /tmp/forge-steps",
        f"USER {agent}",
        'RUN set -e; for step in /tmp/forge-steps/steps/*.sh; do bash "$step"; done',
        "USER root",
        "RUN rm -rf /tmp/forge-steps",
        "",
    ])


SEEDED_STEPS = "/opt/forge-steps"


def _seeded_steps(start: str, count: int) -> str:
    """A seeded task makes its data when the episode starts, so the steps cannot run at build: the image only
    carries them, and forge runs them (as the agent) right after the seed command, then deletes them."""
    return "\n".join([
        "",
        f"# forge tasks variants: start at milestone {start!r}; the first {count} solution step(s) run when the",
        "# episode starts, after the seed command (forge_start_steps), and are deleted before the agent starts",
        "USER root",
        f"COPY {STEPS_FOLDER}/ {SEEDED_STEPS}/",
        f"RUN chmod -R a+rX {SEEDED_STEPS}",
        "",
    ])


def _variant_manifest(text: str, task: Task, start: str) -> str:
    """task.toml with the variant's name and the variant fields under [metadata]."""
    lines = [f'forge_variant_of = "{task.id}"', f'forge_start_milestone = "{start}"']
    if task.seed_command:
        lines.append(f'forge_start_steps = "{SEEDED_STEPS}"')
    text = re.sub(r'(?m)^(\s*name\s*=\s*")([^"]*)(")', lambda m: f"{m.group(1)}{m.group(2)}{SEPARATOR}{start}"
                  f"{m.group(3)}", text, count=1)
    text = re.sub(r"(?m)^\s*forge_(variant_of|start_milestone|start_steps)\s*=.*\n?", "", text)
    header = r"(?m)^[ \t]*\[metadata\][ \t]*(#.*)?$"
    if re.search(header, text):
        return re.sub(header, lambda m: m.group(0) + "\n" + "\n".join(lines), text, count=1)
    return text.rstrip("\n") + "\n\n[metadata]\n" + "\n".join(lines) + "\n"


def make_variants(task: Task, out_dir: Path, *, overwrite: bool = False, dry_run: bool = False) -> VariantResult:
    """Write the variants of one training task into out_dir (usually tasks/train)."""
    if task.split != "train":
        raise TaskToolError(f"{task.id}: variants are made only from training tasks (a test task would leak)")
    if task.start_milestone is not None or task.metadata.get("forge_variant_of"):
        raise TaskToolError(f"{task.id} is itself a variant")
    if task.generated:
        raise TaskToolError(f"{task.id} is a bug-fix task made by forge")
    if len(task.milestones) < 2:
        raise TaskToolError(f"{task.id}: needs at least two forge_milestones")
    if task.dockerfile_dir is None and not task.docker_image:
        raise TaskToolError(f"{task.id}: no environment/Dockerfile or docker_image to build on")
    steps = solution_steps(task)
    result = VariantResult(task.id)
    for index, start in enumerate(task.milestones[1:], start=1):
        name = f"{task.path.name}{SEPARATOR}{start}"
        target = out_dir / name
        if target.exists() and not overwrite:
            result.skipped.append(name)
            continue
        result.created.append(name)
        if dry_run:
            continue
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(task.path, target, symlinks=True,
                        ignore=shutil.ignore_patterns(".forge", "__pycache__", f"*{SEPARATOR}*"))
        environment = target / "environment"
        environment.mkdir(exist_ok=True)
        dockerfile = environment / "Dockerfile"
        base = dockerfile.read_text(encoding="utf-8") if dockerfile.is_file() else f"FROM {task.docker_image}\n"
        # The steps keep their place in solution/ (helpers next to them still resolve), minus solve.sh and
        # the steps of the milestones the agent still has to do.
        copied = environment / STEPS_FOLDER
        if copied.exists():
            shutil.rmtree(copied)
        shutil.copytree(task.solution_dir, copied, symlinks=False,
                        ignore=shutil.ignore_patterns("solve.sh", "mutants", *[p.name for p in steps[index:]]))
        restore = _last_user(base)
        lines = _seeded_steps(start, index) if task.seed_command else _build_steps(task, start, index)
        dockerfile.write_text(base.rstrip("\n") + "\n" + lines
                              + (f"USER {restore}\n" if restore else ""), encoding="utf-8")
        manifest = target / "task.toml"
        manifest.write_text(_variant_manifest(manifest.read_text(encoding="utf-8"), task, start), encoding="utf-8")
    return result
