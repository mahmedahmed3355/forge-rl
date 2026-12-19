"""Bridge between forge-rl tasks and the Harbor task format.

forge-rl keeps a lightweight task manifest (`task.toml`: id/domain/split/verify_cmd)
so the RL loop can load and reward tasks quickly. Harbor uses a richer manifest
(`[task]`, `[seed]`, `[verifier]`, `[agent]`, `[environment]`, healthcheck) and runs
the verifier inside a container with an ops daemon.

This adapter lets the two interoperate:

  * `from_harbor(dir)`  — load a Harbor task package as a forge-rl Task so it can be
                          used as an RL training / eval environment.
  * `to_harbor(task, out)` — scaffold a Harbor manifest from a forge-rl Task so a task
                             authored here can be submitted to / run on Harbor.

NOTE (confirm against your Harbor version): forge-rl rewards by running `verify_cmd`
and reading a numeric last line. Harbor grades via its own verifier entrypoint
(e.g. `grade.py`) inside the container. `from_harbor` wires `verify_cmd` to that
entrypoint; keep the grader's final stdout line a reward in [0, 1] for the RL loop.
"""
from __future__ import annotations

from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .task_loader import Task

# How a Harbor grader is invoked inside its environment. Override per deployment.
HARBOR_VERIFY_CMD = "python grade.py"


def from_harbor(task_dir: str | Path, split: str = "train",
                verify_cmd: str = HARBOR_VERIFY_CMD,
                answer_file: str = "submission.txt") -> Task:
    """Load a Harbor task package as a forge-rl Task.

    Reads the Harbor `[task]` / `[environment]` tables and the instruction file,
    and exposes them through the forge-rl Task contract used by the harness.
    """
    path = Path(task_dir).expanduser().resolve()
    manifest = path / "task.toml"
    if not manifest.is_file():
        raise FileNotFoundError(f"{path}: Harbor task.toml not found")
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    task_tbl = data.get("task", {})
    env_tbl = data.get("environment", {})
    verifier_tbl = data.get("verifier", {})

    name = str(task_tbl.get("name", path.name))
    task_id = name.split("/")[-1]                     # "owner/slug" -> "slug"
    keywords = task_tbl.get("keywords", [])
    domain = str(keywords[0]) if keywords else "general"

    instruction_file = next(
        (p for p in (path / "instruction.md", path / "instructions.md") if p.is_file()),
        None,
    )
    instruction = instruction_file.read_text(encoding="utf-8").strip() if instruction_file \
        else str(task_tbl.get("description", "")).strip()
    if not instruction:
        raise ValueError(f"{path}: no instruction text found")

    timeout = int(float(verifier_tbl.get("timeout_sec", 300)))
    return Task(
        id=task_id, domain=domain, difficulty="unknown", split=split, path=path,
        instruction=instruction, verify_cmd=verify_cmd,
        oracle_cmd=None, answer_file=answer_file, timeout_seconds=timeout,
    )


def to_harbor(task: Task, out_dir: str | Path, owner: str = "forge-rl",
              gpus: int = 0, cpus: int = 2, memory_mb: int = 7168) -> Path:
    """Scaffold a Harbor-format task.toml from a forge-rl Task.

    Produces the manifest only; copy instruction.md / tests / solution alongside it.
    Fill the `[seed]` table before submitting to Harbor (it ties the task to a seed).
    """
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = f'''schema_version = "1.1"

[task]
name = "{owner}/{task.id}"
description = "TODO: one-paragraph task description."
keywords = ["{task.domain}", "long-horizon"]

[seed]
# TODO: fill from your seed claim before submitting to Harbor.
id = ""
category = ""
language = ""

[verifier]
timeout_sec = {float(task.timeout_seconds)}
user = "root"

[agent]
timeout_sec = {float(task.timeout_seconds * 3)}
user = "ubuntu"

[environment]
build_timeout_sec = 3600.0
cpus = {cpus}
memory_mb = {memory_mb}
storage_mb = 10240
gpus = {gpus}
allow_internet = false
'''
    (out / "task.toml").write_text(manifest, encoding="utf-8")
    (out / "instruction.md").write_text(task.instruction + "\n", encoding="utf-8")
    return out
