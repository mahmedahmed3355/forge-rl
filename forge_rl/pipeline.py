"""The end-to-end pipeline behind `forge run`.

    validate -> baseline -> calibrate -> warmup -> train -> evaluate -> report

Every stage records its status in `runs/<name>/state.json`, so an interrupted
run continues where it stopped (`forge resume`). GPU-heavy stages run in their
own subprocess, which guarantees GPU memory is fully released between the
evaluation model, the SFT trainer and the GRPO trainer.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from .agent.loop import read_jsonl, run_episodes, write_jsonl
from .agent.policies import make_local_policy, make_teacher_policy
from .agents import load_agent
from .config import ForgeConfig, detect_gpus, load_config, resolve_auto_model
from .env.docker import ImageCache
from .env.runtime import SandboxFactory
from .eval.evaluate import evaluate, load_summary
from .eval.metrics import per_task
from .tasks.loader import load_split
from .tasks.model import Task
from .tasks.validate import ValidationReport, validate_tasks

STAGES = ["validate", "baseline", "calibrate", "warmup", "train", "evaluate", "report"]
# Stages that share one subprocess (they reuse the same loaded model).
PROCESS_GROUPS = [["validate"], ["baseline", "calibrate"], ["warmup"], ["train"], ["evaluate"], ["report"]]
GPU_STAGES = {"baseline", "calibrate", "warmup", "train", "evaluate"}


class StageError(RuntimeError):
    pass


# ------------------------------------------------------------------- run
class Run:
    def __init__(self, cfg: ForgeConfig, name: str):
        self.cfg = cfg
        self.name = name
        self.dir = cfg.runs_dir / name
        self.state_path = self.dir / "state.json"
        self.state: dict[str, Any] = {}
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    # -- creation / lookup
    @classmethod
    def create(cls, cfg: ForgeConfig, name: str | None = None) -> Run:
        name = name or datetime.now().strftime("run-%Y%m%d-%H%M%S")
        run = cls(cfg, name)
        if run.state_path.exists():
            raise StageError(f"run '{name}' already exists; use `forge resume {name}`")
        run.dir.mkdir(parents=True, exist_ok=True)
        model = resolve_auto_model(cfg)
        (run.dir / "config.yaml").write_text(yaml.safe_dump(_config_for_run(cfg), sort_keys=False),
                                             encoding="utf-8")
        run.state = {"name": name, "created_at": time.time(), "model": model, "policy_base": model,
                     "base_model": model, "start_adapter": cfg.model.adapter, "stages": {}, "gpus": detect_gpus()}
        run.save()
        return run

    @classmethod
    def open(cls, project_dir: str | Path, name: str | None = None) -> Run:
        base = load_config(project_dir)
        runs = base.runs_dir
        if name is None:
            candidates = sorted((p for p in runs.glob("*/state.json")), key=lambda p: p.stat().st_mtime)
            if not candidates:
                raise StageError(f"no runs found in {runs}")
            name = candidates[-1].parent.name
        run_config = runs / name / "config.yaml"
        if not run_config.is_file():
            raise StageError(f"run '{name}' not found in {runs}")
        cfg = load_config(project_dir, config_file=run_config)
        return cls(cfg, name)

    # -- state
    def save(self) -> None:
        if os.environ.get("RANK", "0") != "0":
            return  # only the main process of a multi-GPU launch writes state
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def reload(self) -> None:
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    def stage(self, name: str) -> dict[str, Any]:
        return self.state.setdefault("stages", {}).get(name, {})

    def mark(self, name: str, status: str, detail: str = "", **extra: Any) -> None:
        stages = self.state.setdefault("stages", {})
        entry = stages.setdefault(name, {})
        entry.update({"status": status, "detail": detail, **extra})
        entry["started_at" if status == "running" else "updated_at"] = time.time()
        self.save()

    def done(self, name: str) -> bool:
        return self.stage(name).get("status") in ("done", "skipped")

    # -- tasks
    def tasks(self, split: str) -> list[Task]:
        ids = self.state.get(f"{split}_ids")
        if ids is None:
            raise StageError("tasks have not been validated for this run yet")
        directory = self.cfg.train_dir if split == "train" else self.cfg.test_dir
        loaded, _ = load_split(directory, split)
        by_id = {t.id: t for t in loaded}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise StageError(f"tasks disappeared since validation: {', '.join(missing[:5])}")
        return [by_id[i] for i in ids]


def _config_for_run(cfg: ForgeConfig) -> dict[str, Any]:
    data = cfg.to_dict()
    data.pop("project_dir", None)
    paths = data["paths"]
    for key in ("train_tasks", "test_tasks", "runs_dir", "cache_dir", "trajectory_store"):
        paths[key] = str(cfg.resolve(paths[key]))
    return data


# --------------------------------------------------------------- context

def _agent_meta(cfg: ForgeConfig) -> dict[str, Any]:
    agent = load_agent(cfg)
    return {"agent": agent.describe()["agent"], "tools": agent.tool_names}

@dataclass
class Context:
    """Injection points (tests replace Docker and the model with fakes)."""
    images: ImageCache | None = None
    sandbox_factory: SandboxFactory | None = None
    policy_factory: Callable[..., Any] | None = None
    merger: Callable[..., Any] | None = None          # (base, adapter, out_dir) -> merged dir
    log: Callable[[str], None] = print
    _policy: Any = None
    _store: Any = None
    _policy_key: Any = None
    _adapter: Any = None
    extras: dict[str, Any] = field(default_factory=dict)

    def policy(self, cfg: ForgeConfig, model: str, adapter: str | None = None, *, lora_capable: bool = False,
               temperature: float | None = None) -> Any:
        temp = cfg.eval.temperature if temperature is None else temperature
        key = (model, lora_capable)
        if self._policy is not None and self._policy_key == key and hasattr(self._policy, "set_adapter"):
            self._policy.set_adapter(adapter)
            self._adapter = adapter
        elif self._policy is not None and self._policy_key == key and self._adapter == adapter:
            pass                               # same weights already loaded
        else:
            self.release()
            factory = self.policy_factory or make_local_policy
            self._policy = factory(cfg, model, adapter, backend=cfg.eval.backend, temperature=temp,
                                   lora_capable=lora_capable)
            self._policy_key = key
            self._adapter = adapter
        if hasattr(self._policy, "temperature"):
            self._policy.temperature = temp   # same weights, different sampling: no reload
        return self._policy

    def store(self, cfg: ForgeConfig) -> Any:
        """The project's trajectory store (None when replay.enabled is false)."""
        if not cfg.replay.enabled:
            return None
        if self._store is None:
            from .replay.store import TrajectoryStore
            self._store = TrajectoryStore(cfg.trajectory_store_dir)
        return self._store

    def record(self, cfg: ForgeConfig, run: Run, trajectories: list[Any], source: str,
               step: int | None = None) -> None:
        store = self.store(cfg)
        if store is None or not trajectories:
            return
        from .replay.store import record_from_trajectory
        store.add(record_from_trajectory(t, run=run.name, source=source, task_hash=t.task_hash, policy_step=step,
                                         meta={"temperature": cfg.eval.temperature if source == "eval"
                                               else cfg.agent.temperature, **_agent_meta(cfg)})
                  for t in trajectories)

    def release(self) -> None:
        if self._policy is not None:
            close = getattr(self._policy, "close", None)
            if close:
                close()
        self._policy = None
        self._policy_key = None
        self._adapter = None
        if self._store is not None:
            self._store.close()
            self._store = None


# ---------------------------------------------------------------- stages
def start_model(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    """The weights every stage starts from: the base model, or base + model.adapter merged once per run.

    With several GPUs (accelerate), rank 0 merges and the other ranks wait for it.
    """
    adapter = run.state.get("start_adapter")
    out = run.dir / "start-model"
    marker = out / "FORGE_MERGED"
    if not adapter or run.state.get("start_merged"):
        return run.state["model"]
    if os.environ.get("RANK", "0") == "0" and not marker.is_file():
        from .config import adapter_base_model
        base = run.state["model"]
        trained_on = adapter_base_model(adapter)
        if trained_on and trained_on.rstrip("/") != base.rstrip("/") and Path(trained_on).name != Path(base).name:
            ctx.log(f"[forge] warning: the adapter was trained on {trained_on}, the run uses {base}")
        ctx.log(f"[forge] merging the starting adapter {adapter} into {base} (once per run) ...")
        ctx.release()
        if ctx.merger is not None:
            ctx.merger(base, adapter, out)
        else:
            from .train.sft import merge_adapter
            merge_adapter(base, Path(adapter), out)
        marker.write_text(adapter, encoding="utf-8")
    deadline = time.monotonic() + 7200
    while not marker.is_file():
        if time.monotonic() > deadline:
            raise StageError("timed out waiting for rank 0 to merge model.adapter")
        time.sleep(5)
    run.state.update(model=str(out), policy_base=str(out), start_merged=True)
    run.save()
    return str(out)


def stage_validate(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    def progress(record) -> None:
        mark = {"valid": "ok", "invalid": "INVALID", "unverified": "unverified"}[record.status]
        ctx.log(f"  [{record.split}] {record.task_id}: {mark}" + (
            f" - {record.reasons[0]}" if record.reasons else ""))

    report = validate_tasks(cfg, images=ctx.images, sandbox_factory=ctx.sandbox_factory, progress=progress)
    report.save(run.dir / "validation.json")
    train_ids = report.usable_ids("train", cfg.validation.allow_unverified)
    test_ids = report.usable_ids("test", cfg.validation.allow_unverified)
    run.state["train_ids"], run.state["test_ids"] = train_ids, test_ids
    categories = {(t.split, t.task_id): t.category for t in report.tasks}
    run.state["train_categories"] = sorted({categories[("train", i)] for i in train_ids})
    run.state["test_categories"] = sorted({categories[("test", i)] for i in test_ids})
    run.save()
    counts = report.counts()
    if not test_ids:
        raise StageError("no valid test tasks: put held-out tasks in "
                         f"{cfg.paths.test_tasks} (see runs/{run.name}/validation.json for problems)")
    if not train_ids:
        raise StageError(f"no valid training tasks in {cfg.paths.train_tasks} "
                         f"(see runs/{run.name}/validation.json)")
    return f"train {len(train_ids)} usable / test {len(test_ids)} usable; counts {counts}"


def stage_baseline(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    start_model(cfg, run, ctx)
    out = run.dir / "eval"
    if (out / "baseline.json").is_file():
        return "already evaluated"
    policy = ctx.policy(cfg, run.state["model"], lora_capable=True)
    summary = evaluate(cfg, run.tasks("test"), policy, label="baseline", out_dir=out, step=0,
                       images=ctx.images, sandbox_factory=ctx.sandbox_factory,
                       sink=lambda ts: ctx.record(cfg, run, ts, "eval", 0))
    return f"base model pass@1 = {summary['pass@1']:.3f} on {summary['tasks']} test tasks"


def stage_calibrate(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    start_model(cfg, run, ctx)
    tasks = run.tasks("train")
    if not cfg.calibration.enabled:
        run.state["calibration"] = {"enabled": False, "selected": [t.id for t in tasks]}
        run.save()
        return "disabled: training on every valid task"
    out = run.dir / "calibration"
    path = out / "trajectories.jsonl"
    trajectories = read_jsonl(path)
    if not trajectories:
        policy = ctx.policy(cfg, run.state["model"], lora_capable=True, temperature=cfg.agent.temperature)
        jobs = [(task, attempt) for attempt in range(cfg.calibration.attempts) for task in tasks]
        trajectories = run_episodes(jobs, policy, cfg, images=ctx.images, sandbox_factory=ctx.sandbox_factory)
        write_jsonl(path, trajectories)
        ctx.record(cfg, run, trajectories, "calibration", 0)
    table = per_task(trajectories)
    rates = {task_id: row["pass_rate"] for task_id, row in table.items()}
    selected, dropped = [], {}
    for task in tasks:
        rate = rates.get(task.id, 0.0)
        if cfg.calibration.drop_always_solved and rate >= 1.0:
            dropped[task.id] = "always solved (nothing to learn)"
        elif cfg.calibration.drop_never_solved and rate <= 0.0:
            dropped[task.id] = "never solved"
        else:
            selected.append(task.id)
    note = ""
    if not selected:
        selected = [t.id for t in tasks]
        dropped = {}
        note = ("every training task was filtered out (the base model already solves them all or never solves "
                "any); keeping all of them. Add harder tasks or enable warm-up for a useful learning signal.")
    mean_rate = mean(rates.values()) if rates else 0.0
    run.state["train_ids"] = selected
    run.state["train_categories"] = sorted({t.category for t in tasks if t.id in selected})
    run.state["calibration"] = {"enabled": True, "pass_rates": rates, "mean_pass_rate": mean_rate,
                                "selected": selected, "dropped": dropped, "note": note}
    run.save()
    summary = f"mean train pass rate {mean_rate:.2f}; {len(selected)} tasks kept, {len(dropped)} dropped"
    return f"{summary}. WARNING: {note}" if note else summary


def _warmup_wanted(cfg: ForgeConfig, run: Run) -> tuple[bool, str]:
    setting = str(cfg.warmup.enabled).lower()
    if setting == "false":
        return False, "disabled in config"
    if cfg.warmup.data:
        return True, f"imported data ({cfg.warmup.data})"
    if setting == "true":
        return True, "enabled in config"
    calib = run.state.get("calibration", {})
    if not calib.get("enabled"):
        if cfg.warmup.teacher.base_url:
            return True, "teacher configured (no calibration data)"
        return False, "no calibration data and no teacher"
    rate = calib.get("mean_pass_rate", 0.0)
    if rate < cfg.warmup.auto_threshold:
        return True, f"base model solves {rate:.0%} of training attempts (< {cfg.warmup.auto_threshold:.0%})"
    return False, f"base model already solves {rate:.0%} of training attempts"


def stage_warmup(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    start_model(cfg, run, ctx)
    from .train.sft import merge_adapter, run_sft, select_examples, to_sft_rows
    wanted, reason = _warmup_wanted(cfg, run)
    if not wanted:
        run.state["warmup"] = {"ran": False, "reason": reason}
        run.save()
        raise _Skip(reason)
    out = run.dir / "warmup"
    if cfg.warmup.data:
        from .importers import read_sft_rows
        data = cfg.resolve(cfg.warmup.data)
        if not data.is_file():
            raise StageError(f"warmup.data: no file at {data} (make it with forge import)")
        rows = read_sft_rows(data)
        if not rows:
            raise StageError(f"warmup.data: {data} has no rows")
        extra = cfg.chat_template_kwargs()
        if extra:
            rows = [{**row, "chat_template_kwargs": extra} for row in rows]
        ctx.release()
        adapter = run_sft(cfg, rows, run.state["model"], out / "sft", log=ctx.log)
        merged = merge_adapter(run.state["model"], adapter, out / "merged")
        run.state["policy_base"] = str(merged)
        run.state["warmup"] = {"ran": True, "reason": reason, "source": str(data), "examples": len(rows)}
        run.save()
        return f"SFT on {len(rows)} imported trajectories ({data.name})"
    tasks = [t for t in run.tasks("train")]
    teacher = make_teacher_policy(cfg)
    trajectories = read_jsonl(out / "trajectories.jsonl")
    if not trajectories:
        if teacher is not None:
            ctx.log(f"  collecting demonstrations from teacher {teacher.name}")
            jobs = [(task, a) for a in range(cfg.warmup.attempts_per_task) for task in tasks]
            trajectories = run_episodes(jobs, teacher, cfg, images=ctx.images, sandbox_factory=ctx.sandbox_factory)
            ctx.record(cfg, run, trajectories, "warmup")
        else:
            ctx.log("  no teacher configured: reusing the base model's successful calibration attempts")
            trajectories = read_jsonl(run.dir / "calibration" / "trajectories.jsonl")
        write_jsonl(out / "trajectories.jsonl", trajectories)
    examples = select_examples(trajectories)
    info = {"ran": False, "reason": reason, "source": teacher.name if teacher else "self",
            "collected": len(trajectories), "successful": sum(t.success for t in trajectories),
            "examples": len(examples), "tasks_covered": len({t.task_id for t in examples})}
    if not examples:
        info["reason"] = (reason + "; but no successful clean trajectories were found. Configure "
                          "warmup.teacher with a stronger model, or add easier training tasks.")
        run.state["warmup"] = info
        run.save()
        raise _Skip(info["reason"])
    ctx.release()
    rows = to_sft_rows(examples, cfg.chat_template_kwargs(), load_agent(cfg).tool_schemas())
    adapter = run_sft(cfg, rows, run.state["model"], out / "sft", log=ctx.log)
    merged = merge_adapter(run.state["model"], adapter, out / "merged")
    run.state["policy_base"] = str(merged)
    info["ran"] = True
    run.state["warmup"] = info
    run.save()
    return f"SFT on {len(examples)} successful trajectories covering {info['tasks_covered']} tasks"


def stage_train(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    start_model(cfg, run, ctx)
    from .train.grpo import train_grpo
    ctx.release()
    priors = (run.state.get("calibration") or {}).get("pass_rates")
    if (run.state.get("warmup") or {}).get("ran"):
        priors = None                     # warm-up changed the model: calibration rates are out of date
    final = train_grpo(cfg, run.tasks("train"), run.state["policy_base"], run.dir / "grpo",
                       images=ctx.images, log=ctx.log, run_name=run.name, priors=priors)
    run.state["adapter"] = str(final)
    run.save()
    return f"adapter saved to {final}"


def checkpoints_to_evaluate(grpo_dir: Path, stride: int) -> list[tuple[str, Path, int | None]]:
    checkpoints = sorted((p for p in grpo_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                         key=lambda p: int(p.name.split("-")[-1]))
    chosen = checkpoints[::max(1, stride)]
    items: list[tuple[str, Path, int | None]] = [
        (f"step-{int(p.name.split('-')[-1])}", p, int(p.name.split("-")[-1])) for p in chosen]
    final = grpo_dir / "final"
    if final.is_dir():
        final_step = _final_step(grpo_dir)
        if final_step is None and checkpoints:
            final_step = int(checkpoints[-1].name.split("-")[-1])
        # A checkpoint saved at the last step holds the same weights as `final`: evaluate it once.
        items = [item for item in items if item[2] != final_step]
        items.append(("final", final, final_step))
    return items


def is_adapter(path: Path) -> bool:
    return (Path(path) / "adapter_config.json").is_file()


def _final_step(grpo_dir: Path) -> int | None:
    try:
        history = json.loads((grpo_dir / "log_history.json").read_text(encoding="utf-8"))
        steps = [int(e["step"]) for e in history if "step" in e]
        return max(steps) if steps else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def stage_evaluate(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    start_model(cfg, run, ctx)
    out = run.dir / "eval"
    items = checkpoints_to_evaluate(run.dir / "grpo", cfg.eval.checkpoint_stride)
    if not items:
        raise StageError("no trained checkpoints found; run the train stage first")
    tasks = run.tasks("test")
    lines = []
    if run.state.get("policy_base") != run.state.get("model") and not (out / "warmup.json").is_file():
        # Measure the warm-up (SFT) model on its own so the report can separate SFT from RL gains.
        policy = ctx.policy(cfg, run.state["policy_base"], None, lora_capable=True)
        summary = evaluate(cfg, tasks, policy, label="warmup", out_dir=out, step=0,
                           images=ctx.images, sandbox_factory=ctx.sandbox_factory,
                           sink=lambda ts: ctx.record(cfg, run, ts, "eval", 0))
        lines.append(f"warm-up model: pass@1 {summary['pass@1']:.3f}")
        ctx.log(f"  {lines[-1]}")
    for label, adapter, step in items:
        if (out / f"{label}.json").is_file():
            continue
        if is_adapter(adapter):
            policy = ctx.policy(cfg, run.state["policy_base"], str(adapter), lora_capable=True)
        else:   # full fine-tuning (train.lora.enabled: false): the checkpoint is a whole model
            policy = ctx.policy(cfg, str(adapter), None)
        summary = evaluate(cfg, tasks, policy, label=label, out_dir=out, step=step,
                           images=ctx.images, sandbox_factory=ctx.sandbox_factory,
                           sink=functools.partial(ctx.record, cfg, run, source="eval", step=step))
        lines.append(f"{label}: pass@1 {summary['pass@1']:.3f}")
        ctx.log(f"  {lines[-1]}")
    return "; ".join(lines) or "all checkpoints already evaluated"


def stage_report(cfg: ForgeConfig, run: Run, ctx: Context) -> str:
    from .report.build import build_report
    paths = build_report(run.dir)
    return f"report written to {paths['html']}"


class _Skip(Exception):
    pass


STAGE_FUNCS: dict[str, Callable[[ForgeConfig, Run, Context], str]] = {
    "validate": stage_validate, "baseline": stage_baseline, "calibrate": stage_calibrate,
    "warmup": stage_warmup, "train": stage_train, "evaluate": stage_evaluate, "report": stage_report,
}


def run_stages_in_process(run: Run, stages: list[str], ctx: Context | None = None, force: bool = False) -> None:
    ctx = ctx or Context()
    try:
        for name in stages:
            run.reload()
            if run.done(name) and not force:
                ctx.log(f"[forge] {name}: already done")
                continue
            ctx.log(f"[forge] {name} ...")
            run.mark(name, "running")
            try:
                detail = STAGE_FUNCS[name](run.cfg, run, ctx)
                run.mark(name, "done", detail)
                ctx.log(f"[forge] {name}: {detail}")
            except _Skip as skip:
                run.mark(name, "skipped", str(skip))
                ctx.log(f"[forge] {name}: skipped - {skip}")
            except Exception as exc:
                run.mark(name, "failed", f"{type(exc).__name__}: {exc}")
                raise
    finally:
        ctx.release()


# --------------------------------------------------------------- orchestration
def _launcher(stages: list[str], cfg: ForgeConfig) -> list[str]:
    if "train" in stages:
        gpus = len(detect_gpus())
        if gpus > 1 and shutil.which("accelerate"):
            return ["accelerate", "launch", "--num_processes", str(gpus), "-m", "forge_rl.stages"]
    return [sys.executable, "-m", "forge_rl.stages"]


def run_pipeline(run: Run, stages: list[str] | None = None, *, isolate: bool = True,
                 ctx: Context | None = None, log: Callable[[str], None] = print, force: bool = False) -> None:
    wanted = stages or STAGES
    unknown = [s for s in wanted if s not in STAGES]
    if unknown:
        raise StageError(f"unknown stage(s): {', '.join(unknown)}; choose from {', '.join(STAGES)}")
    for group in PROCESS_GROUPS:
        todo = [s for s in group if s in wanted and (force or not run.done(s))]
        if not todo:
            continue
        if isolate and any(s in GPU_STAGES for s in todo):
            argv = [*_launcher(todo, run.cfg), "--project", run.cfg.project_dir, "--run", run.name, *todo]
            if force:
                argv.append("--force")
            log(f"[forge] starting {' + '.join(todo)} in a fresh process")
            code = subprocess.call(argv)
            run.reload()
            if code != 0:
                raise StageError(f"stage {' + '.join(todo)} failed (exit {code}); see `forge status {run.name}`")
        else:
            run_stages_in_process(run, todo, ctx or Context(log=log), force=force)
            run.reload()


def latest_summaries(run_dir: Path) -> dict[str, Any]:
    return {p.stem: load_summary(p) for p in sorted((run_dir / "eval").glob("*.json"))}


def load_validation(run_dir: Path) -> ValidationReport | None:
    path = run_dir / "validation.json"
    return ValidationReport.load(path) if path.is_file() else None
