"""What the commands share, without any printing: find tasks, open runs, pick the model and the policy.

The CLI (`forge_rl.cli`) only parses options, calls these and prints. Library users and notebooks can call
them directly; every problem the user can fix is a `ServiceError` with a message meant for them.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .config import ForgeConfig as Config
    from .pipeline import Run
    from .tasks.model import Task

SPLITS = ("train", "test")


class ServiceError(Exception):
    """A problem the user can fix; the message says how."""


# ------------------------------------------------------------------ tasks
def split_dir(cfg: Config, split: str) -> Path:
    if split not in SPLITS:
        raise ServiceError(f"--split must be train or test, not {split!r}")
    return cfg.train_dir if split == "train" else cfg.test_dir


def load_tasks(cfg: Config, split: Optional[str] = None, only: Optional[list[str]] = None) -> list[Task]:
    """Every loadable task of one split (or both), optionally only the given ids."""
    from .tasks.loader import load_split
    tasks: list[Task] = []
    for name in (split,) if split else SPLITS:
        loaded, _ = load_split(split_dir(cfg, name), name)
        tasks += [t for t in loaded if not only or t.id in only]
    return tasks


def find_task(cfg: Config, task_id: str, split: Optional[str] = None) -> Task:
    found = next((t for t in load_tasks(cfg, split) if t.id == task_id), None)
    if found is None:
        raise ServiceError(f"task {task_id!r} not found" + (f" in tasks/{split}" if split else ""))
    return found


def usable_tasks(cfg: Config, split: str, skip_validation: bool = False) -> list[Task]:
    """The tasks of a split that `forge validate` passed (all loadable ones with skip_validation)."""
    from .tasks.validate import ValidationReport
    tasks = load_tasks(cfg, split)
    if not skip_validation:
        report_path = cfg.cache_dir / "validation.json"
        if not report_path.is_file():
            raise ServiceError("run `forge validate` first (or pass --skip-validation)")
        usable = set(ValidationReport.load(report_path).usable_ids(split, cfg.validation.allow_unverified))
        tasks = [t for t in tasks if t.id in usable]
    if not tasks:
        raise ServiceError(f"no usable {split} tasks")
    return tasks


def task_hashes(cfg: Config) -> dict[str, str]:
    """Content hash of every current task (the trajectory store keeps older versions apart)."""
    return {t.id: t.content_hash for t in load_tasks(cfg)}


def require_docker(cfg: Config, why: str) -> None:
    from .env.docker import docker_available
    ok, detail = docker_available(cfg.sandbox.docker_bin)
    if not ok:
        raise ServiceError(f"{why}: {detail}")


# ------------------------------------------------------------------- runs
def open_run(project: str | Path, name: Optional[str] = None) -> Run:
    """A run by name (default: the latest one)."""
    from .pipeline import Run, StageError
    try:
        return Run.open(project, name)
    except StageError as exc:
        raise ServiceError(str(exc)) from exc


def run_dirs(cfg: Config, names: list[str]) -> list[Path]:
    """Run folders from run names or paths."""
    dirs = []
    for name in names:
        path = Path(name)
        path = path if (path / "state.json").is_file() else cfg.runs_dir / name
        if not (path / "state.json").is_file():
            raise ServiceError(f"run not found: {name}")
        dirs.append(path)
    return dirs


def trained_model(the_run: Run, *, for_serving: bool = False) -> tuple[str, Optional[str]]:
    """(base model, LoRA adapter or None) of a run's trained agent.

    for_serving also accepts what `forge export` merged, and a full fine-tune (a checkpoint without an
    adapter_config.json is the whole model)."""
    if for_serving and (the_run.dir / "model" / "config.json").is_file():
        return str(the_run.dir / "model"), None
    base, lora = the_run.state["policy_base"], the_run.state.get("adapter")
    if not lora:
        raise ServiceError(f"run {the_run.name} has no trained adapter yet")
    if for_serving and not (Path(lora) / "adapter_config.json").is_file():
        return lora, None
    return base, lora


def export_adapter(the_run: Run, checkpoint: Optional[str] = None) -> Path:
    adapter = Path(checkpoint) if checkpoint else the_run.dir / "grpo" / "final"
    if not adapter.is_dir():
        raise ServiceError(f"adapter not found: {adapter}")
    return adapter


# ----------------------------------------------------------------- policy
def select_policy(cfg: Config, *, project: str | Path = ".", endpoint: Optional[str] = None,
                  endpoint_model: Optional[str] = None, api_key_env: str = "OPENAI_API_KEY",
                  model: Optional[str] = None, adapter: Optional[str] = None, run: Optional[str] = None,
                  teacher: bool = False, temperature: Optional[float] = None) -> tuple[Any, str]:
    """The policy the user asked for, and its trajectory source ("teacher" or "self").

    Precedence: an OpenAI-compatible endpoint, then the configured teacher, then a local model: a run's
    trained adapter, or --model/--adapter, or model.name with model.adapter. temperature None keeps the
    policy's default."""
    from .agent.policies import make_endpoint_policy, make_local_policy, make_teacher_policy
    from .config import resolve_auto_model
    if endpoint:
        if not endpoint_model:
            raise ServiceError("--endpoint needs --endpoint-model")
        policy = make_endpoint_policy(cfg, endpoint, endpoint_model, api_key_env)
        if temperature is not None:
            policy.temperature = temperature
        return policy, "teacher"
    if teacher:
        configured = make_teacher_policy(cfg)
        if configured is None:
            raise ServiceError("set warmup.teacher.base_url and warmup.teacher.model in forge.yaml, or pass --endpoint")
        return configured, "teacher"
    if run:
        base, lora = trained_model(open_run(project, run))
    else:
        base = model or resolve_auto_model(cfg)
        lora = adapter or (None if model else cfg.model.adapter)
    if temperature is None:
        return make_local_policy(cfg, base, lora, backend=cfg.eval.backend), "self"
    return make_local_policy(cfg, base, lora, backend=cfg.eval.backend, temperature=temperature), "self"
