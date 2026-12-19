"""`forge` command line."""
from __future__ import annotations

import json
import platform
import shutil
import sys
import webbrowser
from importlib import resources
from pathlib import Path
from typing import NoReturn, Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .config import ConfigError, detect_gpus, load_config, merge_overrides, pick_model_for_gpu

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="forge-rl: train terminal agents with reinforcement learning on your own tasks.")
console = Console()

ProjectOpt = typer.Option(".", "--project", "-p", help="Project directory (contains forge.yaml and tasks/).")
SetOpt = typer.Option(None, "--set", "-s", help="Override a config value, e.g. -s train.max_steps=50 (repeatable).")


def _cfg(project: str, overrides: Optional[list[str]] = None):
    try:
        return load_config(project, merge_overrides(overrides or []))
    except ConfigError as exc:
        console.print(f"[red]config error:[/] {exc}")
        raise typer.Exit(2) from exc


def _fail(message: str, code: int = 1) -> NoReturn:
    console.print(f"[red]error:[/] {message}")
    raise typer.Exit(code)


# ------------------------------------------------------------------ init
@app.command()
def init(directory: str = typer.Argument(".", help="Where to create the project."),
         examples: bool = typer.Option(False, "--examples", help="Add 3 training and 2 test example tasks.")):
    """Create a project: forge.yaml, tasks/train, tasks/test."""
    root = Path(directory).expanduser().resolve()
    (root / "tasks" / "train").mkdir(parents=True, exist_ok=True)
    (root / "tasks" / "test").mkdir(parents=True, exist_ok=True)
    templates = resources.files("forge_rl") / "templates"
    config = root / "forge.yaml"
    if not config.exists():
        config.write_text((templates / "forge.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("runs/\n.forge/\n", encoding="utf-8")
    if examples:
        with resources.as_file(templates / "examples") as src:
            for split in ("train", "test"):
                for task in sorted((Path(src) / split).iterdir()):
                    dest = root / "tasks" / split / task.name
                    if not dest.exists():
                        shutil.copytree(task, dest)
                        for script in dest.rglob("*.sh"):
                            script.chmod(0o755)
    console.print(f"[green]Project ready at {root}[/]\n")
    console.print("Next steps:")
    console.print("  1. Put training tasks in [bold]tasks/train/[/] and held-out tasks in [bold]tasks/test/[/]"
                  " (Harbor format: task.toml, instruction.md, environment/, tests/test.sh, solution/solve.sh)")
    console.print("  2. [bold]forge doctor[/]     check Docker, GPU and packages")
    console.print("  3. [bold]forge validate[/]   prove every task is gradeable")
    console.print("  4. [bold]forge run[/]        validate → baseline → warm-up → RL → evaluation → report")


# ---------------------------------------------------------------- doctor
@app.command()
def doctor(project: str = ProjectOpt):
    """Check that this machine can run forge-rl."""
    from .env.docker import docker_available
    from .tasks.loader import load_split
    cfg = _cfg(project)
    table = Table(show_header=True, header_style="bold")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")
    ok_all = True

    def row(name: str, ok: bool | None, detail: str) -> None:
        nonlocal ok_all
        status = "[green]ok[/]" if ok else ("[yellow]optional[/]" if ok is None else "[red]missing[/]")
        ok_all &= ok is not False
        table.add_row(name, status, detail)

    row("python", sys.version_info >= (3, 10), platform.python_version())
    docker_ok, docker_detail = docker_available(cfg.sandbox.docker_bin)
    row("docker daemon", docker_ok, docker_detail if docker_ok else f"{docker_detail} (needed for every stage)")
    gpus = detect_gpus()
    row("GPU", bool(gpus) or None, ", ".join(f"{g['name']} {g['memory_gb']}GB" for g in gpus)
        or "none found (needed for baseline, warm-up, training and evaluation)")
    if gpus:
        row("auto model", True, pick_model_for_gpu(gpus))
    for module, needed in (("torch", True), ("transformers", True), ("trl", True), ("peft", True),
                           ("datasets", True), ("accelerate", True), ("vllm", None)):
        try:
            mod = __import__(module)
            row(module, True, getattr(mod, "__version__", "installed"))
        except Exception:
            row(module, False if needed else None,
                "pip install 'terminal-forge-rl[train]'" if needed else "pip install 'terminal-forge-rl[vllm]' (faster rollouts)")
    for split, directory in (("train", cfg.train_dir), ("test", cfg.test_dir)):
        tasks, errors = load_split(directory, split)
        row(f"{split} tasks", bool(tasks), f"{len(tasks)} loaded, {len(errors)} unreadable in {directory}")
    try:
        from .agents import load_agent
        from .reward import load_shaping
        agent = load_agent(cfg)
        row("agent", True, f"{agent.describe()['agent']} (tools: {', '.join(agent.tool_names)})")
        if cfg.reward.shaping:
            load_shaping(cfg.reward.shaping)
            row("reward shaping", True, ", ".join(cfg.reward.shaping))
    except Exception as exc:
        row("agent", False, str(exc))
    console.print(table)
    if not ok_all:
        raise typer.Exit(1)


@app.command("check-model")
def check_model_cmd(model: Optional[str] = typer.Argument(None, help="HF model id or local path (default: model.name)."),
                    project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt):
    """Check that a model's chat template works with your agent's tools, TRL and the parsers (tokenizer only)."""
    from .agents import load_agent
    from .modelcheck import FAIL, OK, check_model
    cfg = _cfg(project, overrides)
    name = model or cfg.model.name
    if name == "auto":
        _fail("model.name is 'auto' (picked from the GPU at run time); pass a model: forge check-model Qwen/Qwen3-8B")
    agent = load_agent(cfg)
    checks = check_model(name, agent.tool_schemas(), chat_template_kwargs=cfg.chat_template_kwargs(),
                         tool_parser=cfg.model.tool_parser, max_model_len=cfg.model.max_model_len)
    table = Table(show_header=True, header_style="bold", title=f"{name} with agent '{agent.name}'")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail", overflow="fold")
    colors = {OK: "green", FAIL: "red"}
    for check in checks:
        table.add_row(check.name, f"[{colors.get(check.status, 'yellow')}]{check.status}[/]", check.detail)
    console.print(table)
    if any(c.status == FAIL for c in checks):
        raise typer.Exit(1)


# -------------------------------------------------------------- validate
@app.command()
def validate(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
             split: Optional[str] = typer.Option(None, help="Only 'train' or 'test'."),
             task: Optional[list[str]] = typer.Option(None, "--task", "-t", help="Only these task ids."),
             no_docker: bool = typer.Option(False, "--no-docker", help="Static checks only (fast, no containers)."),
             no_cache: bool = typer.Option(False, "--no-cache", help="Re-run every Docker check."),
             as_json: bool = typer.Option(False, "--json", help="Print the full report as JSON.")):
    """Check every task: layout, image build, oracle passes, doing nothing fails, no leaks, no train/test overlap."""
    from .env.docker import docker_available
    from .tasks.validate import validate_tasks
    cfg = _cfg(project, overrides)
    if no_cache:
        cfg.validation.use_cache = False
    if not no_docker:
        ok, detail = docker_available(cfg.sandbox.docker_bin)
        if not ok:
            _fail(f"Docker is not available ({detail}). Start Docker or use --no-docker for static checks.")
    splits = (split,) if split else ("train", "test")
    if split and split not in ("train", "test"):
        _fail("--split must be train or test")
    with console.status("validating tasks (building images, running oracles)..."):
        report = validate_tasks(cfg, splits=splits, docker=not no_docker, only=set(task) if task else None)
    out = cfg.cache_dir / "validation.json"
    report.save(out)
    if as_json:
        console.print_json(json.dumps(report.to_dict()))
        return
    table = Table(header_style="bold")
    for column in ("split", "task", "status", "oracle", "nop", "notes"):
        table.add_column(column, overflow="fold")
    colors = {"valid": "green", "invalid": "red", "unverified": "yellow"}
    for item in sorted(report.tasks, key=lambda t: (t.split, t.status != "invalid", t.task_id)):
        oracle = ",".join(f"{r:g}" for r in item.oracle_rewards) or "-"
        nop = "-" if item.nop_reward is None else f"{item.nop_reward:g}"
        notes = "; ".join(item.reasons or item.warnings)[:200] + (" (cached)" if item.cached else "")
        table.add_row(item.split, item.task_id, f"[{colors[item.status]}]{item.status}[/]", oracle, nop, notes)
    console.print(table)
    for error in report.load_errors:
        console.print(f"[red]unreadable task[/] {error['path']}: {error['message']}")
    counts = report.counts()
    console.print("  ".join(f"{s}: {c['valid']} valid, {c['invalid']} invalid, {c['unverified']} unverified"
                            for s, c in counts.items()))
    console.print(f"[dim]full report: {out}[/]")
    if any(t.status == "invalid" for t in report.tasks) or report.load_errors:
        raise typer.Exit(1)


# ------------------------------------------------------------------ eval
@app.command("eval")
def eval_cmd(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
             model: Optional[str] = typer.Option(None, help="HF model id or local path (default: config model)."),
             adapter: Optional[str] = typer.Option(None, help="LoRA adapter directory to load on top."),
             endpoint: Optional[str] = typer.Option(None, help="OpenAI-compatible base URL instead of a local model."),
             endpoint_model: Optional[str] = typer.Option(None, help="Model name for --endpoint."),
             api_key_env: str = typer.Option("OPENAI_API_KEY", help="Env var holding the endpoint API key."),
             split: str = typer.Option("test", help="train or test."),
             attempts: Optional[int] = typer.Option(None, help="Attempts per task (default eval.attempts)."),
             label: str = typer.Option("eval", help="Name of the result files."),
             skip_validation: bool = typer.Option(False, help="Use every loadable task, even unvalidated ones.")):
    """Measure any model (local, adapter or API) on the validated tasks of a split."""
    from .agent.policies import make_endpoint_policy, make_local_policy
    from .config import resolve_auto_model
    from .eval.evaluate import evaluate
    from .tasks.loader import load_split
    from .tasks.validate import ValidationReport
    cfg = _cfg(project, overrides)
    tasks, _ = load_split(cfg.train_dir if split == "train" else cfg.test_dir, split)
    if not skip_validation:
        report_path = cfg.cache_dir / "validation.json"
        if not report_path.is_file():
            _fail("run `forge validate` first (or pass --skip-validation)")
        usable = set(ValidationReport.load(report_path).usable_ids(split, cfg.validation.allow_unverified))
        tasks = [t for t in tasks if t.id in usable]
    if not tasks:
        _fail(f"no usable {split} tasks")
    if endpoint:
        if not endpoint_model:
            _fail("--endpoint needs --endpoint-model")
        policy = make_endpoint_policy(cfg, endpoint, endpoint_model, api_key_env)
    else:
        policy = make_local_policy(cfg, model or resolve_auto_model(cfg),
                                   adapter or (None if model else cfg.model.adapter), backend=cfg.eval.backend)
    out = cfg.cache_dir / "evals"
    try:
        summary = evaluate(cfg, tasks, policy, label=label, out_dir=out, attempts=attempts,
                           on_done=lambda t: console.print(f"  {t.task_id}#{t.attempt}: reward {t.reward:g} "
                                                           f"({t.turns} commands, {t.termination})"))
    finally:
        policy.close()
    _print_summary(summary)
    console.print(f"[dim]details: {out / (label + '.json')}[/]")


def _print_summary(summary: dict) -> None:
    table = Table(header_style="bold")
    table.add_column("metric")
    table.add_column("value")
    for key, value in summary.get("pass_at", {}).items():
        lo, hi = value["ci95"]
        table.add_row(key, f"{value['value']:.1%}  (95% CI {lo:.1%}–{hi:.1%})")
    table.add_row("mean reward", f"{summary['mean_reward']:.3f}")
    table.add_row("commands / episode", f"{summary['mean_turns']:.1f}")
    table.add_row("episode endings", ", ".join(f"{k}: {v}" for k, v in summary["terminations"].items()))
    if summary.get("hacking_flags"):
        table.add_row("[red]hacking flags[/]", json.dumps(summary["hacking_flags"]))
    console.print(table)


# ------------------------------------------------------------------- run
@app.command()
def run(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
        name: Optional[str] = typer.Option(None, help="Run name (default: run-<timestamp>)."),
        stages: Optional[str] = typer.Option(None, help="Comma-separated subset, e.g. validate,baseline."),
        in_process: bool = typer.Option(False, help="Do not isolate GPU stages in subprocesses (debugging).")):
    """Everything: validate → baseline → calibrate → warm-up → GRPO → evaluate checkpoints → report."""
    from .env.docker import docker_available
    from .pipeline import Run, StageError, run_pipeline
    cfg = _cfg(project, overrides)
    ok, detail = docker_available(cfg.sandbox.docker_bin)
    if not ok:
        _fail(f"Docker is not available: {detail}")
    try:
        the_run = Run.create(cfg, name)
        console.print(f"[bold]run {the_run.name}[/] · model {the_run.state['model']} · {the_run.dir}")
        run_pipeline(the_run, stages.split(",") if stages else None, isolate=not in_process, log=console.print)
    except StageError as exc:
        _fail(str(exc))
    _finish(the_run)


@app.command()
def resume(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."),
           project: str = ProjectOpt,
           stages: Optional[str] = typer.Option(None, help="Comma-separated subset to (re)run."),
           force: bool = typer.Option(False, help="Re-run the selected stages even if they are done."),
           in_process: bool = typer.Option(False)):
    """Continue an interrupted run (training resumes from its last checkpoint)."""
    from .pipeline import Run, StageError, run_pipeline
    try:
        the_run = Run.open(project, name)
        console.print(f"[bold]resuming {the_run.name}[/]")
        run_pipeline(the_run, stages.split(",") if stages else None, isolate=not in_process,
                     log=console.print, force=force)
    except StageError as exc:
        _fail(str(exc))
    _finish(the_run)


def _finish(the_run) -> None:
    report = the_run.dir / "report" / "report.html"
    console.print("[green]done.[/]" + (f" Report: {report}" if report.exists() else ""))


@app.command()
def status(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt):
    """Show the stages of a run."""
    from .pipeline import STAGES, Run, StageError
    try:
        the_run = Run.open(project, name)
    except StageError as exc:
        _fail(str(exc))
    state = the_run.state
    console.print(f"[bold]{the_run.name}[/] · model {state.get('model')} · policy base {state.get('policy_base')}")
    table = Table(header_style="bold")
    table.add_column("stage")
    table.add_column("status")
    table.add_column("detail", overflow="fold")
    colors = {"done": "green", "failed": "red", "running": "cyan", "skipped": "yellow"}
    for stage in STAGES:
        entry = state.get("stages", {}).get(stage, {})
        st = entry.get("status", "pending")
        table.add_row(stage, f"[{colors.get(st, 'dim')}]{st}[/]", entry.get("detail", ""))
    console.print(table)
    log = the_run.dir / "grpo" / "rollouts.jsonl"
    if log.is_file():
        lines = log.read_text(encoding="utf-8").splitlines()[-200:]
        rewards = [json.loads(line)["reward"] for line in lines if line.strip()]
        if rewards:
            console.print(f"training rollouts: {sum(1 for _ in log.open())} so far, "
                          f"mean reward of the last {len(rewards)}: {sum(rewards) / len(rewards):.3f}")


@app.command()
def report(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt,
           open_browser: bool = typer.Option(False, "--open", help="Open the HTML report.")):
    """(Re)build the report of a run: what the agent learned, its level, and the improvement."""
    from .pipeline import Run, StageError
    from .report.build import build_report
    try:
        the_run = Run.open(project, name)
    except StageError as exc:
        _fail(str(exc))
    paths = build_report(the_run.dir)
    console.print(f"[green]report:[/] {paths['html']}\n[dim]{paths['md']}\n{paths['json']}[/]")
    console.print(paths["md"].read_text(encoding="utf-8"))
    if open_browser:
        webbrowser.open(paths["html"].as_uri())


@app.command()
def compare(runs: list[str] = typer.Argument(..., help="Two or more run names (or paths to run folders)."),
            project: str = ProjectOpt,
            out: Optional[str] = typer.Option(None, help="Also write compare.json / compare.md here.")):
    """Compare runs: seed studies (mean ± spread) and ablations (which config keys differ)."""
    from .report.compare import compare_runs, render_markdown
    cfg = _cfg(project)
    dirs = []
    for name in runs:
        path = Path(name)
        path = path if (path / "state.json").is_file() else cfg.runs_dir / name
        if not (path / "state.json").is_file():
            _fail(f"run not found: {name}")
        dirs.append(path)
    result = compare_runs(dirs)
    text = render_markdown(result)
    console.print(text)
    if out:
        target = Path(out)
        target.mkdir(parents=True, exist_ok=True)
        (target / "compare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (target / "compare.md").write_text(text, encoding="utf-8")
        console.print(f"[dim]written to {target}[/]")


@app.command()
def export(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt,
           out: Optional[str] = typer.Option(None, help="Output directory (default: runs/<run>/model)."),
           checkpoint: Optional[str] = typer.Option(None, help="Adapter dir to export (default: final)."),
           push_to_hub: Optional[str] = typer.Option(None, help="Also upload to this Hugging Face repo id."),
           public: bool = typer.Option(False, help="Make the Hub repo public.")):
    """Merge the trained LoRA into the model weights and save (optionally push) it."""
    from .pipeline import Run, StageError
    from .train.export import export_model
    try:
        the_run = Run.open(project, name)
    except StageError as exc:
        _fail(str(exc))
    adapter = Path(checkpoint) if checkpoint else the_run.dir / "grpo" / "final"
    if not adapter.is_dir():
        _fail(f"adapter not found: {adapter}")
    target = Path(out) if out else the_run.dir / "model"
    with console.status("merging adapter..."):
        export_model(the_run.state["policy_base"], adapter, target, push_to_hub, private=not public)
    console.print(f"[green]model saved to {target}[/]" + (f" and pushed to {push_to_hub}" if push_to_hub else ""))


@app.command()
def cleanup(project: str = ProjectOpt):
    """Remove every container left behind by forge-rl."""
    from .env.docker import cleanup_all
    cfg = _cfg(project)
    console.print(f"removed {cleanup_all(cfg.sandbox.docker_bin)} container(s)")


# -------------------------------------------------------------- trajectories
traj_app = typer.Typer(no_args_is_help=True, help="Inspect and export the trajectory store (every attempt ever made).")
app.add_typer(traj_app, name="traj")


def _store_and_hashes(project: str, all_versions: bool):
    from .replay.store import TrajectoryStore
    from .tasks.loader import load_split
    cfg = _cfg(project)
    store = TrajectoryStore(cfg.trajectory_store_dir)
    hashes = None
    if not all_versions:
        hashes = {}
        for split, directory in (("train", cfg.train_dir), ("test", cfg.test_dir)):
            tasks, _ = load_split(directory, split)
            hashes.update({t.id: t.content_hash for t in tasks})
    return cfg, store, hashes


@traj_app.command("stats")
def traj_stats(project: str = ProjectOpt, split: Optional[str] = typer.Option(None, help="train or test."),
               all_versions: bool = typer.Option(False, help="Include trajectories of older task versions.")):
    """Attempts, successes and sources per task."""
    _, store, hashes = _store_and_hashes(project, all_versions)
    rows = store.stats(current_hashes=hashes, split=split)
    table = Table(header_style="bold")
    for column in ("split", "task", "attempts", "unique", "solved", "rate", "best", "sources", "tokens", "tampered"):
        table.add_column(column)
    for r in rows:
        table.add_row(r["split"], r["task_id"], str(r["attempts"]), str(r["unique"]), str(r["successes"]),
                      f"{r['success_rate']:.0%}", f"{r['best_reward']:g}", ",".join(r["sources"]),
                      str(r["with_tokens"]), str(r["severe"]) if r["severe"] else "")
    console.print(table)
    total = store.count()
    console.print(f"[dim]{total} trajectories in {store.root}"
                  + ("" if all_versions else " (counts above: current task versions only)") + "[/]")
    store.close()


@traj_app.command("ls")
def traj_ls(project: str = ProjectOpt, task: Optional[str] = typer.Option(None, "--task", "-t"),
            source: Optional[str] = typer.Option(None, help="eval, calibration, warmup, grpo or external."),
            run_name: Optional[str] = typer.Option(None, "--run"),
            solved: Optional[bool] = typer.Option(None, "--solved/--failed", help="Only solved or only failed."),
            include_tampered: bool = typer.Option(False, help="Include episodes with severe reward-hacking flags."),
            all_versions: bool = typer.Option(False), limit: int = typer.Option(20)):
    """List trajectories, newest first."""
    _, store, hashes = _store_and_hashes(project, all_versions)
    rows = store.query(task_ids=[task] if task else None, sources=[source] if source else None, run=run_name,
                       success=solved, include_severe=include_tampered, current_hashes=hashes, limit=limit)
    table = Table(header_style="bold")
    for column in ("id", "task", "split", "source", "run", "step", "reward", "turns", "end"):
        table.add_column(column)
    for r in rows:
        table.add_row(r["id"][:10], r["task_id"], r["split"], r["source"], r["run"],
                      "" if r["policy_step"] is None else str(r["policy_step"]),
                      f"{r['reward']:g}" + (" [red]tampered[/]" if r["severe"] else ""), str(r["turns"]), r["termination"])
    console.print(table)
    store.close()


@traj_app.command("show")
def traj_show(record_id: str = typer.Argument(..., help="Trajectory id (a prefix is enough)."),
              project: str = ProjectOpt, full: bool = typer.Option(False, help="Print tool outputs too.")):
    """Show one trajectory: reward breakdown, commands, conversation."""
    _, store, _ = _store_and_hashes(project, True)
    record = store.get(record_id)
    store.close()
    if record is None:
        _fail(f"no trajectory {record_id}")
    console.print(f"[bold]{record.task_id}[/] ({record.split}) · {record.source} · run {record.run} · "
                  f"step {record.policy_step} · reward {record.reward:g} (verifier {record.verifier_reward:g}, "
                  f"penalty {record.penalty:g})")
    for reason in record.reward_reasons:
        console.print(f"  [yellow]{reason}[/]")
    if record.logprobs is not None or record.completion_ids is not None:
        console.print(f"  tokens: {len(record.completion_ids or [])} completion tokens, logprobs "
                      f"{'recorded' if record.logprobs else 'not recorded'}, advantage {record.advantage}")
    for message in record.messages or []:
        role = message.get("role")
        if role == "system":
            continue
        content = (message.get("content") or "").strip()
        if role == "tool":
            console.print(f"[dim]tool> {content if full else content[:300]}[/]")
        elif role == "assistant":
            for call in message.get("tool_calls") or []:
                console.print(f"[cyan]call> {call['function']['name']} {json.dumps(call['function']['arguments'])[:300]}[/]")
            if content:
                console.print(f"[green]agent> {content[:600]}[/]")
        else:
            console.print(f"[bold]{role}>[/] {content[:600]}")


@traj_app.command("export")
def traj_export(out: str = typer.Argument(..., help="Output .jsonl file."), project: str = ProjectOpt,
                fmt: str = typer.Option("sft", "--format", help="raw | sft (successful conversations) | pairs (DPO/KTO)."),
                source: Optional[list[str]] = typer.Option(None, help="Only these sources (repeatable)."),
                include_test: bool = typer.Option(False, help="Also export TEST-split trajectories (never train on them)."),
                all_versions: bool = typer.Option(False)):
    """Export a clean training pool: training split, current task versions, no tampering, no duplicates."""
    from .agents import load_agent
    from .replay.store import export_records
    cfg, store, hashes = _store_and_hashes(project, all_versions)
    if include_test:
        console.print("[yellow]warning: exporting test-split trajectories; training on them contaminates evaluation[/]")
    rows = store.query(split=None if include_test else "train", sources=source, current_hashes=hashes,
                       include_severe=False, dedupe=True)
    records = store.load(rows)
    store.close()
    count = export_records(records, Path(out), fmt, load_agent(cfg).tool_schemas())
    console.print(f"wrote {count} {fmt} rows from {len(records)} trajectories to {out}")


@app.command()
def version():
    """Print the forge-rl version."""
    console.print(__version__)


def _exit_on_sigterm() -> None:
    """SIGTERM (docker stop, a cloud VM shutting down, `kill`) unwinds like Ctrl-C, so `finally` blocks and
    atexit handlers remove every container this process started."""
    import signal

    def handler(signum, frame):
        raise SystemExit(128 + signum)
    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not in the main thread
        pass


def main() -> None:
    _exit_on_sigterm()
    app()


if __name__ == "__main__":
    main()
