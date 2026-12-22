"""`forge` command line."""
from __future__ import annotations

import json
import platform
import shutil
import sys
import webbrowser
from importlib import resources
from pathlib import Path
from typing import Any, NoReturn, Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .config import ConfigError, detect_gpus, load_config, merge_overrides, pick_model_for_gpu

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="forge-rl: train terminal agents with reinforcement learning on your own tasks.")
console = Console()


def _show_version(value: bool) -> None:
    if value:
        print(f"forge-rl {__version__}")
        raise typer.Exit()


@app.callback()
def _main(version: bool = typer.Option(False, "--version", callback=_show_version, is_eager=True,
                                       help="Show the version and exit.")) -> None:
    """forge-rl: train terminal agents with reinforcement learning on your own tasks."""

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
    from .agents import load_agent
    from .serve import detect_tool_format
    fmt, _ = detect_tool_format(the_run.state["policy_base"], the_run.cfg.model.tool_parser,
                                load_agent(the_run.cfg).tool_schemas(), the_run.cfg.chat_template_kwargs())
    with console.status("merging adapter..."):
        export_model(the_run.state["policy_base"], adapter, target, push_to_hub, private=not public, tool_format=fmt)
    console.print(f"[green]model saved to {target}[/]" + (f" and pushed to {push_to_hub}" if push_to_hub else ""))


@app.command()
def cleanup(project: str = ProjectOpt):
    """Remove every container left behind by forge-rl."""
    from .env.docker import cleanup_all
    cfg = _cfg(project)
    console.print(f"removed {cleanup_all(cfg.sandbox.docker_bin)} container(s)")


# -------------------------------------------------------------- trajectories
@app.command()
def audit(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
          split: Optional[str] = typer.Option(None, help="train or test (default both)."),
          task: Optional[list[str]] = typer.Option(None, "--task", "-t", help="Only these tasks."),
          probe: Optional[list[str]] = typer.Option(None, "--probe", help="Only these probes (repeatable)."),
          as_json: bool = typer.Option(False, "--json")):
    """Try to pass each task's tests WITHOUT solving it (empty outputs, junk, wiped workdir, fake reward...).
    A task whose tests a non-solution passes will teach the model that shortcut: fix it before training."""
    from .env.docker import docker_available
    from .tasks.audit import PROBES, audit_tasks, save_audit
    from .tasks.loader import load_split
    cfg = _cfg(project, overrides)
    probes = tuple(probe) if probe else PROBES
    unknown = [p for p in probes if p not in PROBES]
    if unknown:
        _fail(f"unknown probe(s) {', '.join(unknown)}; available: {', '.join(PROBES)}")
    ok, why = docker_available(cfg.sandbox.docker_bin)
    if not ok:
        _fail(f"forge audit needs Docker: {why}")
    tasks = []
    for split_name, directory in (("train", cfg.train_dir), ("test", cfg.test_dir)):
        if split and split != split_name:
            continue
        loaded, _ = load_split(directory, split_name)
        tasks += [t for t in loaded if not task or t.id in task]
    if not tasks:
        _fail("no tasks to audit")
    with console.status(f"auditing {len(tasks)} task(s) with {len(probes)} probe(s) each ...") as status:
        done = 0

        def progress(_item: Any) -> None:
            nonlocal done
            done += 1
            status.update(f"auditing ... {done}/{len(tasks)}")

        results = audit_tasks(tasks, cfg, probes=probes, progress=progress)
    out = cfg.cache_dir / "audit.json"
    save_audit(results, out)
    if as_json:
        console.print_json(out.read_text(encoding="utf-8"))
        return
    table = Table(header_style="bold")
    for column in ("split", "task", "verdict", *probes, "notes"):
        table.add_column(column, overflow="fold")
    order = ["weak", "oracle_failed", "error", "partial", "robust"]
    colors = {"robust": "green", "partial": "yellow", "weak": "red", "oracle_failed": "red", "error": "red"}
    for item in sorted(results, key=lambda r: (order.index(r.verdict), r.task_id)):
        by_probe = {p.probe: p for p in item.probes}
        cells = []
        for name in probes:
            result = by_probe.get(name)
            if result is None or result.reward is None:
                cells.append("-")
            else:
                color = "red" if result.reward >= cfg.audit.weak_threshold else (
                    "yellow" if result.reward > cfg.audit.partial_threshold else "green")
                cells.append(f"[{color}]{result.reward:.2f}[/]")
        notes = "; ".join([*([item.error] if item.error else []), *item.notes,
                           *(f"{p.probe}: {p.detail}" for p in item.probes if p.detail)])
        table.add_row(item.split, item.task_id, f"[{colors[item.verdict]}]{item.verdict}[/]", *cells, notes[:300])
    console.print(table)
    counts = {v: sum(1 for r in results if r.verdict == v) for v in order}
    console.print(" ".join(f"{k}: {v}" for k, v in counts.items()) + f"   full report: {out}")
    if counts["oracle_failed"]:
        console.print("[red]oracle_failed: the reference solution does not pass its own tests, so the audit cannot "
                      "say the task is robust; run forge validate on it[/]")
    if counts["weak"]:
        console.print("[red]weak tasks reward a non-solution: strengthen their tests (check the content, not "
                      "only that files exist) or keep them out of training[/]")


@app.command()
def failures(run: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt,
             label: str = typer.Option("final", help="baseline, final, warmup or step-N."),
             file: Optional[str] = typer.Option(None, "--file", help="A *.trajectories.jsonl file instead of a run."),
             task: Optional[str] = typer.Option(None, "--task", "-t", help="Only this task.")):
    """Why did the attempts fail? Rule-based categories (looping, out of turns, tool errors, near miss...)."""
    from .agent.loop import read_jsonl
    from .eval.failures import ADVICE, classify, failure_summary
    if file:
        path = Path(file)
    else:
        from .pipeline import Run, StageError
        try:
            the_run = Run.open(project, run)
        except StageError as exc:
            _fail(str(exc))
        path = the_run.dir / "eval" / f"{label}.trajectories.jsonl"
    trajectories = [t for t in read_jsonl(path) if not task or t.task_id == task]
    if not trajectories:
        _fail(f"no trajectories in {path}")
    summary = failure_summary(trajectories)
    console.print(f"{summary['failed']} of {summary['attempts']} attempts failed ({path.name})")
    table = Table(header_style="bold")
    for column in ("reason", "attempts", "what it points at", "example"):
        table.add_column(column, overflow="fold")
    for kind, count in summary["categories"].items():
        example = summary["examples"].get(kind) or {}
        last = " | ".join(str(c)[:60] for c in example.get("last_commands") or [])
        table.add_row(kind.replace("_", " "), str(count), ADVICE[kind],
                      f"{example.get('task_id')} #{example.get('attempt')}: {last}" if example else "")
    console.print(table)
    if task:
        for t in trajectories:
            console.print(f"  attempt {t.attempt}: {classify(t)} (reward {t.reward:g}, {t.turns} calls, {t.termination})")


# ------------------------------------------------------ learn from the store
@app.command()
def collect(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
            teacher: bool = typer.Option(False, "--teacher", help="Use warmup.teacher (or --endpoint) as the policy."),
            endpoint: Optional[str] = typer.Option(None, help="OpenAI-compatible base URL (implies --teacher)."),
            endpoint_model: Optional[str] = typer.Option(None, help="Model name for --endpoint."),
            api_key_env: str = typer.Option("OPENAI_API_KEY", help="Env var holding the endpoint API key."),
            model: Optional[str] = typer.Option(None, help="Local model instead of a teacher (self-collected data)."),
            adapter: Optional[str] = typer.Option(None, help="LoRA adapter on top of --model."),
            attempts: Optional[int] = typer.Option(None, help="Attempts per task (default warmup.attempts_per_task)."),
            task: Optional[list[str]] = typer.Option(None, "--task", "-t", help="Only these training tasks."),
            allow_unvalidated: bool = typer.Option(False, help="Also use tasks `forge validate` has not passed.")):
    """Attempt the TRAINING tasks with a teacher or a local model and keep every attempt in the trajectory store."""
    from .agent.policies import make_endpoint_policy, make_local_policy, make_teacher_policy
    from .config import resolve_auto_model
    from .learn import LearnError, training_tasks
    from .learn import collect as run_collect
    cfg = _cfg(project, overrides)
    try:
        tasks = training_tasks(cfg, allow_unvalidated)
    except LearnError as exc:
        _fail(str(exc))
    if task:
        tasks = [t for t in tasks if t.id in set(task)]
    policy: Any
    if endpoint:
        if not endpoint_model:
            _fail("--endpoint needs --endpoint-model")
        policy, source = make_endpoint_policy(cfg, endpoint, endpoint_model, api_key_env), "teacher"
        policy.temperature = cfg.agent.temperature
    elif teacher:
        policy, source = make_teacher_policy(cfg), "teacher"
        if policy is None:
            _fail("set warmup.teacher.base_url and warmup.teacher.model in forge.yaml, or pass --endpoint")
    else:
        policy = make_local_policy(cfg, model or resolve_auto_model(cfg), adapter or (None if model else cfg.model.adapter),
                                   backend=cfg.eval.backend, temperature=cfg.agent.temperature)
        source = "self"
    try:
        summary = run_collect(cfg, policy, tasks, attempts=attempts or cfg.warmup.attempts_per_task, source=source,
                              log=console.print)
    except LearnError as exc:
        _fail(str(exc))
    finally:
        policy.close()
    console.print(f"stored as run [bold]{summary['run']}[/] (source {source}); next: forge learn sft  or  forge learn dpo")


learn_app = typer.Typer(no_args_is_help=True,
                        help="Train an adapter from the trajectory store (training split only): sft or dpo.")
app.add_typer(learn_app, name="learn")


def _learn(method: str, project: str, overrides: Optional[list[str]], model: Optional[str], out: Optional[str],
           source: Optional[list[str]], max_per_task: Optional[int], merge: bool, dry_run: bool) -> None:
    import time as _time

    from .config import resolve_auto_model
    from .learn import LearnError, dpo_dataset, learn_dpo, learn_sft, sft_dataset
    cfg = _cfg(project, overrides)
    if dry_run:
        if method == "sft":
            rows, n_tasks = sft_dataset(cfg, source, max_per_task)
            console.print(f"{len(rows)} SFT example(s) from {n_tasks} task(s)")
        else:
            pairs = dpo_dataset(cfg, source, max_per_task)
            console.print(f"{len(pairs)} preference pair(s) from {len({p['task_id'] for p in pairs})} task(s)")
        return
    out_dir = Path(out) if out else cfg.runs_dir / _time.strftime(f"learn-{method}-%Y%m%d-%H%M%S")
    base = model or resolve_auto_model(cfg)
    if not model and cfg.model.adapter:            # continue from model.adapter: merge it first
        from .train.sft import merge_adapter
        console.print(f"merging model.adapter {cfg.model.adapter} into {base} ...")
        base = str(merge_adapter(base, Path(cfg.model.adapter), out_dir / "start-model"))
    try:
        fn = learn_sft if method == "sft" else learn_dpo
        summary = fn(cfg, base, out_dir, sources=source, max_per_task=max_per_task, merge=merge, log=console.print)
    except LearnError as exc:
        _fail(str(exc))
    console.print(f"adapter: [bold]{summary['adapter']}[/]" + (f"\nmerged model: {summary['merged']}" if merge else ""))
    console.print(f"measure it: forge eval --model {base} --adapter {summary['adapter']} --label {method}")


LearnModel = typer.Option(None, help="Base model (default: model.name, with model.adapter merged in).")
LearnOut = typer.Option(None, help="Output folder (default runs/learn-<method>-<time>).")
LearnSource = typer.Option(None, help="Only trajectories from these sources (default learn.sources; repeatable).")
LearnMax = typer.Option(None, help="Examples per task (default learn.max_per_task).")
LearnMerge = typer.Option(False, help="Also save base + adapter merged.")
LearnDry = typer.Option(False, "--dry-run", help="Only count the training examples.")


@learn_app.command("sft")
def learn_sft_cmd(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt, model: Optional[str] = LearnModel,
                  out: Optional[str] = LearnOut, source: Optional[list[str]] = LearnSource,
                  max_per_task: Optional[int] = LearnMax, merge: bool = LearnMerge, dry_run: bool = LearnDry):
    """Imitate the successful attempts (distillation from a teacher, or rejection-sampling fine-tuning)."""
    _learn("sft", project, overrides, model, out, source, max_per_task, merge, dry_run)


@learn_app.command("dpo")
def learn_dpo_cmd(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt, model: Optional[str] = LearnModel,
                  out: Optional[str] = LearnOut, source: Optional[list[str]] = LearnSource,
                  max_per_task: Optional[int] = LearnMax, merge: bool = LearnMerge, dry_run: bool = LearnDry):
    """Prefer successful attempts over failed attempts of the same task (needs both)."""
    _learn("dpo", project, overrides, model, out, source, max_per_task, merge, dry_run)


# ------------------------------------------------------------- try / serve
@app.command("try")
def try_cmd(task_id: str = typer.Argument(..., help="Task folder name."), project: str = ProjectOpt,
            overrides: Optional[list[str]] = SetOpt,
            split: Optional[str] = typer.Option(None, help="train or test (default: wherever the task is)."),
            model: Optional[str] = typer.Option(None, help="Local model (default: model.name + model.adapter)."),
            adapter: Optional[str] = typer.Option(None, help="LoRA adapter on top of --model."),
            run: Optional[str] = typer.Option(None, help="Use the trained adapter of this run."),
            endpoint: Optional[str] = typer.Option(None, help="OpenAI-compatible base URL instead of a local model."),
            endpoint_model: Optional[str] = typer.Option(None, help="Model name for --endpoint."),
            api_key_env: str = typer.Option("OPENAI_API_KEY"),
            temperature: Optional[float] = typer.Option(None, help="Sampling temperature (default eval.temperature)."),
            max_chars: int = typer.Option(1500, help="Characters of each message to show.")):
    """Watch the agent work on one task, turn by turn, then see how it was graded."""
    from .agent.loop import run_episodes
    from .agent.policies import make_endpoint_policy, make_local_policy
    from .config import resolve_auto_model
    from .tasks.loader import load_split
    cfg = _cfg(project, overrides)
    found = None
    for split_name, directory in (("train", cfg.train_dir), ("test", cfg.test_dir)):
        if split and split != split_name:
            continue
        tasks, _ = load_split(directory, split_name)
        found = found or next((t for t in tasks if t.id == task_id), None)
    if found is None:
        _fail(f"task {task_id!r} not found" + (f" in tasks/{split}" if split else ""))
    temp = cfg.eval.temperature if temperature is None else temperature
    if endpoint:
        if not endpoint_model:
            _fail("--endpoint needs --endpoint-model")
        policy = make_endpoint_policy(cfg, endpoint, endpoint_model, api_key_env)
        policy.temperature = temp
    else:
        base, lora = model, adapter
        if run:
            from .pipeline import Run, StageError
            try:
                the_run = Run.open(project, run)
            except StageError as exc:
                _fail(str(exc))
            base, lora = the_run.state["policy_base"], the_run.state.get("adapter")
            if not lora:
                _fail(f"run {run} has no trained adapter yet")
        base = base or resolve_auto_model(cfg)
        if lora is None and not model and not run:
            lora = cfg.model.adapter
        policy = make_local_policy(cfg, base, lora, backend=cfg.eval.backend, temperature=temp)
    console.rule(f"[bold]{found.id}[/] ({found.split}, {found.category}, {found.difficulty}) with {policy.name}")
    styles = {"system": "dim", "user": "cyan", "assistant": "green", "tool": "yellow"}

    def show(_task, _attempt, message: dict) -> None:
        role = message["role"]
        text = (message.get("content") or "").strip()
        if role == "system":
            text = text[:200] + (" ..." if len(text) > 200 else "")
        elif len(text) > max_chars:
            text = text[:max_chars // 2] + f"\n... [{len(text) - max_chars} chars] ...\n" + text[-max_chars // 2:]
        header = f"[{styles.get(role, 'white')}]{role}[/]"
        if role == "tool":
            header += f" [dim]{message.get('name', '')}[/]"
        console.print(header)
        if text:
            console.print(text, markup=False, highlight=False)
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments")
            console.print(f"  [bold]-> {fn.get('name')}[/] " + (json.dumps(args, ensure_ascii=False) if args else ""),
                          markup=True, highlight=False)

    try:
        [trajectory] = run_episodes([(found, 0)], policy, cfg, on_message=show)
    finally:
        policy.close()
    color = "green" if trajectory.success else "red"
    console.rule(f"[{color}]reward {trajectory.reward:g}[/] (verifier {trajectory.verifier_reward:g}), "
                 f"{trajectory.turns} tool calls, ended: {trajectory.termination}, {trajectory.duration_sec:.0f}s")
    for reason in trajectory.reward_reasons:
        console.print(f"  {reason}", markup=False)
    for flag in trajectory.flags:
        console.print(f"  [yellow]flag[/] {flag['rule']} ({flag['severity']}): {flag['command'][:120]}", highlight=False)


@app.command()
def serve(run: Optional[str] = typer.Argument(None, help="Run whose trained agent to serve (default: latest)."),
          project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
          model: Optional[str] = typer.Option(None, help="Serve this model instead of a run's result."),
          adapter: Optional[str] = typer.Option(None, help="LoRA adapter on top of --model."),
          host: str = typer.Option("0.0.0.0"), port: int = typer.Option(8000),
          name: str = typer.Option("forge-agent", help="Model name clients ask for."),
          dry_run: bool = typer.Option(False, "--dry-run", help="Only print the command and write agent.json.")):
    """Serve a trained agent with vLLM (right tool-call parser) and write its prompt + tools to agent.json."""
    import os

    from .agents import load_agent
    from .serve import agent_spec, detect_tool_format, format_command, pick_lora_rank, vllm_command
    cfg = _cfg(project, overrides)
    out_dir = Path.cwd()
    if model:
        base, lora = model, adapter
    else:
        from .pipeline import Run, StageError
        try:
            the_run = Run.open(project, run)
        except StageError as exc:
            _fail(f"{exc}; or pass --model")
        out_dir = the_run.dir
        exported = the_run.dir / "model"
        if (exported / "config.json").is_file():
            base, lora = str(exported), None                      # forge export already merged it
        else:
            base, lora = the_run.state["policy_base"], the_run.state.get("adapter")
            if not lora:
                _fail(f"run {the_run.name} has no trained adapter yet")
            if lora and not (Path(lora) / "adapter_config.json").is_file():
                base, lora = lora, None                            # full fine-tune: the checkpoint is the model
    agent = load_agent(cfg)
    fmt, why = detect_tool_format(base, cfg.model.tool_parser, agent.tool_schemas(), cfg.chat_template_kwargs())
    command = vllm_command(base, adapter=lora, tool_format=fmt, host=host, port=port, served_name=name,
                           max_model_len=cfg.model.max_model_len, chat_template_kwargs=cfg.chat_template_kwargs(),
                           lora_rank=pick_lora_rank(lora))
    shown_host = "localhost" if host in ("0.0.0.0", "::") else host
    spec = agent_spec(agent, base_url=f"http://{shown_host}:{port}/v1", served_name=name,
                      chat_template_kwargs=cfg.chat_template_kwargs(), tool_format=fmt)
    spec_path = out_dir / "agent.json"
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"tool-call format: [bold]{fmt}[/] ({why})")
    console.print(f"agent spec (system prompt, tools, turn budget): {spec_path}")
    console.print(format_command(command), markup=False, highlight=False, soft_wrap=True)   # copy-pasteable
    if dry_run:
        return
    if shutil.which("vllm") is None:
        _fail("vllm is not installed: pip install 'terminal-forge-rl[vllm]' (or run the command above elsewhere)")
    os.execvp(command[0], command)


tasks_app = typer.Typer(no_args_is_help=True, help="Create, import and inspect tasks.")
app.add_typer(tasks_app, name="tasks")


@tasks_app.command("new")
def tasks_new(name: str = typer.Argument(..., help="Folder name, e.g. fix-nginx-config."),
              split: str = typer.Option("train", help="train or test."),
              category: str = typer.Option("general"), difficulty: str = typer.Option("medium"),
              project: str = ProjectOpt):
    """Create a task folder (Harbor layout) with every file in place and TODOs to fill in."""
    from .tasks.tools import TaskToolError, scaffold_task
    cfg = _cfg(project)
    if split not in ("train", "test"):
        _fail("--split must be train or test")
    other = cfg.test_dir if split == "train" else cfg.train_dir
    if (other / name).exists():
        _fail(f"{name} already exists in the other split; a task is never in both")
    try:
        path = scaffold_task(cfg.train_dir if split == "train" else cfg.test_dir, name, category=category,
                             difficulty=difficulty)
    except TaskToolError as exc:
        _fail(str(exc))
    console.print(f"created [bold]{path}[/]\n"
                  "  1. instruction.md         what the agent must do\n"
                  "  2. environment/Dockerfile  the starting machine\n"
                  "  3. tests/test.sh          checks the result, writes the reward\n"
                  "  4. solution/solve.sh      a reference solution\n"
                  f"then: forge validate --task {name}")


@tasks_app.command("pull")
def tasks_pull(source: str = typer.Argument(..., help="A folder or a git URL with Harbor tasks."),
               project: str = ProjectOpt,
               split: str = typer.Option("auto", help="auto (stratified train/test split), train or test."),
               test_fraction: float = typer.Option(0.2, help="Share of tasks for tasks/test with --split auto."),
               seed: int = typer.Option(0, help="Changes which tasks go to test."),
               path: Optional[str] = typer.Option(None, "--path", help="Only tasks under this sub-folder."),
               ref: Optional[str] = typer.Option(None, help="Git branch or tag."),
               include: Optional[list[str]] = typer.Option(None, help="Only task names matching this glob (repeatable)."),
               category: Optional[list[str]] = typer.Option(None, help="Only these categories (repeatable)."),
               limit: Optional[int] = typer.Option(None, help="At most this many tasks."),
               overwrite: bool = typer.Option(False, help="Replace tasks that already exist in the same split."),
               dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be copied.")):
    """Import Harbor tasks from a folder or git repository into tasks/train and tasks/test."""
    from .tasks.tools import TaskToolError, pull_tasks
    cfg = _cfg(project)
    tasks_root = cfg.train_dir.parent
    if cfg.test_dir.parent != tasks_root:
        _fail("tasks pull needs tasks/train and tasks/test under the same folder (paths.train_tasks / test_tasks)")
    try:
        with console.status(f"reading tasks from {source} ..."):
            result = pull_tasks(source, tasks_root, split=split, test_fraction=test_fraction, seed=seed,
                                subdir=path, ref=ref, include=include, categories=category, limit=limit,
                                overwrite=overwrite, dry_run=dry_run)
    except TaskToolError as exc:
        _fail(str(exc))
    verb = "would add" if dry_run else "added"
    for split_name in ("train", "test"):
        names = result.added[split_name]
        console.print(f"{verb} {len(names)} task(s) to tasks/{split_name}" + (f": {', '.join(names[:12])}"
                                                                          + (" ..." if len(names) > 12 else "") if names else ""))
    for name, reason in result.skipped:
        console.print(f"[yellow]skipped[/] {name}: {reason}")
    for name, note in result.notes:
        console.print(f"[yellow]note[/] {name}: {note}")
    for where, reason in result.unreadable:
        console.print(f"[red]unreadable[/] {where}: {reason}")
    if not dry_run and any(result.added.values()):
        console.print(f"[dim]sources recorded in {tasks_root / 'SOURCES.json'}[/]\n"
                      "next: forge validate  (only run tasks from sources you trust; never train on a benchmark "
                      "you will report results on)")


@tasks_app.command("stats")
def tasks_stats(project: str = ProjectOpt, as_json: bool = typer.Option(False, "--json")):
    """How many tasks per split, category, difficulty and validation status."""
    from .tasks.tools import task_stats
    cfg = _cfg(project)
    stats = task_stats(cfg.train_dir, cfg.test_dir, cfg.cache_dir / "validation.json")
    if as_json:
        console.print_json(json.dumps(stats))
        return
    table = Table(header_style="bold")
    for column in ("", "train", "test"):
        table.add_column(column, overflow="fold")

    def fmt(value: object) -> str:
        if isinstance(value, dict):
            return ", ".join(f"{k} {v}" for k, v in value.items()) or "-"
        return "-" if value is None else str(value)

    for key in ("tasks", "unreadable", "categories", "difficulty", "validation", "network", "needs_gpu",
                "separate_verifier", "agent_timeout_sec_median"):
        table.add_row(key.replace("_", " "), fmt(stats["train"][key]), fmt(stats["test"][key]))
    console.print(table)
    if stats["test_only_categories"]:
        console.print(f"[yellow]test categories with no training task:[/] {', '.join(stats['test_only_categories'])} "
                      "(fine for measuring transfer; the report marks them as unseen)")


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
