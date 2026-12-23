"""Run a policy on a set of tasks and save trajectories + a metrics summary."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..agent.loop import Trajectory, run_episodes, write_jsonl
from ..config import ForgeConfig
from ..env.docker import ImageCache
from ..env.runtime import SandboxFactory
from ..tasks.model import Task
from .metrics import summarize


def evaluate(cfg: ForgeConfig, tasks: list[Task], policy: Any, *, label: str, out_dir: Path,
             attempts: int | None = None, step: int | None = None, images: ImageCache | None = None,
             sandbox_factory: SandboxFactory | None = None,
             on_done: Callable[[Trajectory], None] | None = None,
             sink: Callable[[list[Trajectory]], None] | None = None) -> dict[str, Any]:
    if not tasks:
        raise ValueError("no tasks to evaluate; refusing to report a misleading score")
    attempts = attempts or cfg.eval.attempts
    jobs = [(task, attempt) for attempt in range(attempts) for task in tasks]
    started = time.time()
    trajectories = run_episodes(jobs, policy, cfg, images=images, sandbox_factory=sandbox_factory, on_done=on_done)
    if sink is not None:
        sink(trajectories)
    ks = sorted({k for k in cfg.eval.k if k <= attempts} | {1})
    summary = summarize(trajectories, ks, cfg.eval.bootstrap_samples)
    if any(t.tier or t.domains or t.milestones for t in tasks):
        from ..tasks.loader import load_split
        from .metrics import structure
        train, _ = load_split(cfg.train_dir, "train")
        extra = structure(trajectories, tasks, train)
        for task_id, milestones in extra.pop("per_task_milestones", {}).items():
            summary["per_task"][task_id]["milestones"] = milestones
        summary.update(extra)
    summary.update({"label": label, "policy": policy.name, "attempts": attempts, "step": step,
                    "split": tasks[0].split, "created_at": started,
                    "wall_time_sec": round(time.time() - started, 1)})
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / f"{label}.trajectories.jsonl", trajectories)
    (out_dir / f"{label}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def load_summary(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
