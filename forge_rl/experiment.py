"""Experiments: several runs of the same project that differ in a few settings, run and compared as one.

An experiment file (YAML) names the project, the settings every run shares, the arms (what differs) and the
seeds. `forge experiment run` checks the machine first, then runs every arm × seed with the normal pipeline
(`forge run`: validate, baseline, calibrate, warm-up, GRPO, evaluate, report), evaluates each final model on
extra held-out projects, and writes one summary. Running it again continues where it stopped: finished
stages are skipped, so a machine that went away costs only the stage it was in.

    name: first-run
    project: ..                       # the project folder (forge.yaml, tasks/), relative to this file
    set:                              # shared by every run
      model.name: Qwen/Qwen3-4B
    arms:                             # what each run changes
      outcome: {reward.milestones: all}
      mean: {reward.milestones: mean}
      gated: {reward.milestones: gated}
    seeds: [1]
    held_out:                         # validated project folders: the base model, then each final model
      ai-code-eval: ../../ai-code-evaluation-benchmarks/forge-project
    preflight: {min_gpus: 1, min_disk_gb: 100}

See docs/experiments.md (Experiment files).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import ConfigError, ForgeConfig, detect_gpus, load_config

# Settings that change only how a model is trained, not how it is evaluated: arms that differ only in
# these can share one baseline evaluation. reward.milestones changes the mean reward of an episode but not
# pass@k (an episode passes when every milestone passes, in every mode) or milestone progress.
TRAINING_ONLY = ("train.", "warmup.", "calibration.", "reward.milestones", "reward.shaping")
BASELINE_FILES = ("baseline.json", "baseline.trajectories.jsonl")


class ExperimentError(RuntimeError):
    """A problem with the experiment file or the machine, found before any GPU time is spent."""


@dataclass
class Planned:
    arm: str
    seed: int | None
    name: str
    overrides: dict[str, Any]


@dataclass
class Experiment:
    path: Path
    name: str
    project: Path
    shared: dict[str, Any]
    arms: dict[str, dict[str, Any]]
    seeds: list[int | None]
    stages: list[str] | None
    share_baseline: bool
    held_out: dict[str, Path]
    preflight: dict[str, Any] = field(default_factory=dict)

    @property
    def out_dir(self) -> Path:
        return self.path.parent / self.name

    def runs(self) -> list[Planned]:
        planned = []
        for arm, changes in self.arms.items():
            for seed in self.seeds:
                overrides = {**self.shared, **changes}
                if seed is not None:
                    overrides["train.seed"] = seed
                suffix = f"-s{seed}" if seed is not None and len(self.seeds) > 1 else ""
                planned.append(Planned(arm, seed, f"{self.name}-{arm}{suffix}", overrides))
        return planned

    def config(self, run: Planned) -> ForgeConfig:
        return load_config(self.project, nested(run.overrides))


def nested(dotted: dict[str, Any]) -> dict[str, Any]:
    """{"train.seed": 1} -> {"train": {"seed": 1}}, merged like repeated -s options."""
    out: dict[str, Any] = {}
    for key, value in dotted.items():
        node = out
        *parents, last = str(key).split(".")
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ExperimentError(f"setting {key} conflicts with another one")
        node[last] = value
    return out


def load_experiment(path: str | Path) -> Experiment:
    file = Path(path).resolve()
    if not file.is_file():
        raise ExperimentError(f"no experiment file at {file}")
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ExperimentError(f"{file.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ExperimentError(f"{file.name} must be a mapping")
    unknown = set(data) - {"name", "project", "set", "arms", "seeds", "stages", "share_baseline", "held_out",
                           "preflight"}
    if unknown:
        raise ExperimentError(f"{file.name}: unknown key(s) {', '.join(sorted(unknown))}")
    name = str(data.get("name") or file.stem)
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ExperimentError("name may contain only letters, digits, - and _")
    project = (file.parent / str(data.get("project", "."))).resolve()
    arms = data.get("arms") or {"default": {}}
    if not isinstance(arms, dict) or not all(isinstance(v or {}, dict) for v in arms.values()):
        raise ExperimentError("arms must map an arm name to the settings it changes")
    seeds = data.get("seeds") or [None]
    if not isinstance(seeds, list) or not all(s is None or isinstance(s, int) for s in seeds):
        raise ExperimentError("seeds must be a list of integers")
    held_out = {str(k): (file.parent / str(v)).resolve() for k, v in (data.get("held_out") or {}).items()}
    stages = data.get("stages")
    return Experiment(file, name, project, dict(data.get("set") or {}), {str(k): dict(v or {}) for k, v in arms.items()},
                      seeds, list(stages) if stages else None, bool(data.get("share_baseline", True)), held_out,
                      dict(data.get("preflight") or {}))


# ------------------------------------------------------------------ preflight
@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def preflight(exp: Experiment, *, require_gpu: bool = True,
              docker_check: Callable[[str], tuple[bool, str]] | None = None,
              gpus: Callable[[], list[dict[str, Any]]] = detect_gpus) -> list[Check]:
    """Everything that would make a run fail late, checked before the first stage."""
    from .env.docker import docker_available
    from .tasks.loader import load_split
    checks: list[Check] = []
    if not (exp.project / "forge.yaml").is_file() and not (exp.project / "tasks").is_dir():
        checks.append(Check("project", False, f"{exp.project} has neither forge.yaml nor tasks/"))
        return checks
    configs = {}
    for run in exp.runs():
        try:
            configs[run.name] = exp.config(run)
        except ConfigError as exc:
            checks.append(Check(f"config {run.arm}", False, str(exc)))
    if len(configs) < len(exp.runs()):
        return checks
    checks.append(Check("configs", True, f"{len(configs)} run(s) load: " + ", ".join(configs)))
    first = next(iter(configs.values()))
    ok, detail = (docker_check or docker_available)(first.sandbox.docker_bin)
    checks.append(Check("docker", ok, detail))
    found = gpus()
    wanted = int(exp.preflight.get("min_gpus", 1))
    if require_gpu:
        checks.append(Check("gpus", len(found) >= wanted,
                            f"{len(found)} found ({', '.join(g['name'] for g in found) or 'none'}), {wanted} needed"))
    runs_dir = first.runs_dir
    runs_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(runs_dir).free / 2**30
    need = float(exp.preflight.get("min_disk_gb", 50))
    checks.append(Check("disk", free >= need, f"{free:.0f} GB free for {runs_dir}, {need:.0f} GB needed"))
    for split, directory in (("train", first.train_dir), ("test", first.test_dir)):
        tasks, errors = load_split(directory, split) if directory.is_dir() else ([], [])
        checks.append(Check(f"{split} tasks", bool(tasks) and not errors,
                            f"{len(tasks)} in {directory}" + (f", {len(errors)} unreadable" if errors else "")))
    for label, project in exp.held_out.items():
        report = project / ".forge" / "validation.json"
        checks.append(Check(f"held-out {label}", report.is_file(),
                            f"validated ({project})" if report.is_file() else
                            f"run forge validate --project {project} first"))
    return checks


# ------------------------------------------------------------------ running
def shares_baseline(exp: Experiment) -> bool:
    """True when the arms differ only in training settings, so one baseline evaluation serves all."""
    if not exp.share_baseline:
        return False
    keys = {k for changes in exp.arms.values() for k in changes}
    return all(k.startswith(TRAINING_ONLY) for k in keys)


def copy_baseline(source: Path, target: Path) -> bool:
    """Put a finished baseline evaluation into another run, so its baseline stage finds it done."""
    if not (source / "eval" / "baseline.json").is_file():
        return False
    (target / "eval").mkdir(parents=True, exist_ok=True)
    for name in BASELINE_FILES:
        if (source / "eval" / name).is_file() and not (target / "eval" / name).is_file():
            shutil.copy2(source / "eval" / name, target / "eval" / name)
    return True


FORGE = [sys.executable, "-c", "from forge_rl.cli import main; main()"]


def held_out_command(project: Path, model: str, adapter: Path | None, label: str) -> list[str]:
    """`forge eval` of a model (and adapter) on another validated project; results in .forge/evals/<label>.json."""
    command = [*FORGE, "eval", "--project", str(project), "--model", model, "--label", label]
    return command + (["--adapter", str(adapter)] if adapter is not None else [])


def final_model(run_dir: Path) -> tuple[str, Path | None] | None:
    """(model, adapter) of a run's final checkpoint, or None before training finished."""
    state = _read(run_dir / "state.json") or {}
    final = run_dir / "grpo" / "final"
    if not final.is_dir() or not state:
        return None
    if (final / "adapter_config.json").is_file():
        return str(state.get("policy_base") or state["model"]), final
    return str(final), None          # full fine-tuning: the checkpoint is the whole model


def held_out_label(exp: Experiment, run: str | None) -> str:
    return f"{exp.name}-baseline" if run is None else run


def run_experiment(exp: Experiment, *, only: list[str] | None = None, log: Callable[[str], Any] = print,
                   pipeline: Callable[..., Any] | None = None,
                   execute: Callable[[list[str]], int] | None = None) -> dict[str, Any]:
    """Run (or continue) every planned run, then the held-out evaluations, then write the summary."""
    from .pipeline import Run, run_pipeline
    pipeline = pipeline or run_pipeline
    execute = execute or (lambda command: subprocess.run(command).returncode)
    planned = [r for r in exp.runs() if not only or r.arm in only]
    if not planned:
        raise ExperimentError(f"no arm named {', '.join(only or [])}; arms: {', '.join(exp.arms)}")
    share = shares_baseline(exp)
    first_dir: Path | None = None

    def held_out(label: str, model: str, adapter: Path | None) -> None:
        for name, project in exp.held_out.items():
            if (project / ".forge" / "evals" / f"{label}.json").is_file():
                continue
            log(f"   held-out {name}: {label}")
            if execute(held_out_command(project, model, adapter, label)) != 0:
                raise ExperimentError(f"the held-out evaluation {label} on {name} failed")

    for run in planned:
        cfg = exp.config(run)
        existing = Run(cfg, run.name)
        the_run = existing if existing.state_path.is_file() else Run.create(cfg, run.name)
        log(f"== {run.name} ({run.arm}{'' if run.seed is None else f', seed {run.seed}'}): {the_run.dir}")
        if share and first_dir is not None and copy_baseline(first_dir, the_run.dir):
            log(f"   baseline shared with {first_dir.name}")
        pipeline(the_run, exp.stages, log=log)
        if first_dir is None:
            first_dir = the_run.dir
            the_run.reload()
            held_out(held_out_label(exp, None), str(the_run.state["model"]), None)
        final = final_model(the_run.dir)
        if final is None:
            log("   held-out: no final model yet")
        else:
            held_out(held_out_label(exp, run.name), *final)
    summary = summarize_experiment(exp)
    write_summary(exp, summary)
    return summary


# ------------------------------------------------------------------ summary
def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _held_out_result(project: Path, label: str) -> dict[str, Any] | None:
    return _read(project / ".forge" / "evals" / f"{label}.json")


def summarize_experiment(exp: Experiment) -> dict[str, Any]:
    rows = []
    for run in exp.runs():
        cfg = exp.config(run)
        run_dir = cfg.runs_dir / run.name
        state = _read(run_dir / "state.json") or {}
        base, final = _read(run_dir / "eval" / "baseline.json"), _read(run_dir / "eval" / "final.json")
        stages = state.get("stages", {})
        row: dict[str, Any] = {
            "arm": run.arm, "seed": run.seed, "run": run.name,
            "stages": {k: v.get("status") for k, v in stages.items()},
            "baseline": base.get("pass@1") if base else None,
            "final": final.get("pass@1") if final else None,
        }
        for label, summary in (("baseline", base), ("final", final)):
            comp = (summary or {}).get("composition") or {}
            row[f"{label}_seen"] = (comp.get("seen") or {}).get("pass@1")
            row[f"{label}_unseen"] = (comp.get("unseen") or {}).get("pass@1")
            row[f"{label}_progress"] = (summary or {}).get("milestone_progress")
        if final:
            episodes = final.get("episodes") or 0
            row["final_flagged"] = (final.get("episodes_with_flags") or 0) / episodes if episodes else None
        row["held_out"] = {label: (_held_out_result(project, run.name) or {}).get("pass@1")
                           for label, project in exp.held_out.items()}
        rows.append(row)
    base = {label: (_held_out_result(project, held_out_label(exp, None)) or {}).get("pass@1")
            for label, project in exp.held_out.items()}
    return {"experiment": exp.name, "file": str(exp.path), "runs": rows, "held_out_baseline": base,
            "shared_baseline": shares_baseline(exp)}


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def render_summary(summary: dict[str, Any]) -> str:
    held = sorted({k for r in summary["runs"] for k in r["held_out"]})
    lines = [f"# Experiment {summary['experiment']}", "",
             "pass@1 on the test split (an episode passes when every milestone passes, in every reward mode); "
             "seen / unseen: test tasks whose combination of domains is / is not in training; progress: share "
             "of milestones passed per episode.", "",
             "| " + " | ".join(["arm", "seed", "baseline", "final", "seen (base → final)", "unseen (base → final)",
                                "progress (base → final)", "flagged", *(f"held-out {h}" for h in held)]) + " |",
             "|" + "---|" * (8 + len(held))]
    for r in summary["runs"]:
        lines.append(
            f"| {r['arm']} | {_fmt(r['seed'])} | {_fmt(r['baseline'])} | {_fmt(r['final'])} | "
            f"{_fmt(r['baseline_seen'])} → {_fmt(r['final_seen'])} | {_fmt(r['baseline_unseen'])} → "
            f"{_fmt(r['final_unseen'])} | {_fmt(r['baseline_progress'])} → {_fmt(r['final_progress'])} | "
            f"{'-' if r.get('final_flagged') is None else format(r['final_flagged'], '.0%')} |"
            + "".join(f" {_fmt(r['held_out'].get(h))} |" for h in held))
    if held:
        lines += ["", "Held-out, base model: " + ", ".join(
            f"{h} {_fmt(summary['held_out_baseline'].get(h))}" for h in held)]
    lines += ["", "Stages:", ""]
    for r in summary["runs"]:
        done = ", ".join(f"{k} {v}" for k, v in r["stages"].items()) or "not started"
        lines.append(f"- `{r['run']}`: {done}")
    if summary["shared_baseline"]:
        lines += ["", "The arms differ only in training settings, so they share the first run's baseline."]
    return "\n".join(lines) + "\n"


def write_summary(exp: Experiment, summary: dict[str, Any]) -> Path:
    exp.out_dir.mkdir(parents=True, exist_ok=True)
    (exp.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    path = exp.out_dir / "summary.md"
    path.write_text(render_summary(summary), encoding="utf-8")
    return path
