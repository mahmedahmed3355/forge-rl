"""Whole runs: run, resume, status, report, compare, export, failures."""
from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from ._common import ProjectOpt, SetOpt, console, fail, get_cfg, user_errors


def run(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
        name: Optional[str] = typer.Option(None, help="Run name (default: run-<timestamp>)."),
        stages: Optional[str] = typer.Option(None, help="Comma-separated subset, e.g. validate,baseline."),
        in_process: bool = typer.Option(False, help="Do not isolate GPU stages in subprocesses (debugging).")):
    """Everything: validate → baseline → calibrate → warm-up → GRPO → evaluate checkpoints → report."""
    from ..env.docker import docker_available
    from ..pipeline import Run, StageError, run_pipeline
    cfg = get_cfg(project, overrides)
    ok, detail = docker_available(cfg.sandbox.docker_bin)
    if not ok:
        fail(f"Docker is not available: {detail}")
    try:
        the_run = Run.create(cfg, name)
        console.print(f"[bold]run {the_run.name}[/] · model {the_run.state['model']} · {the_run.dir}")
        run_pipeline(the_run, stages.split(",") if stages else None, isolate=not in_process, log=console.print)
    except StageError as exc:
        fail(str(exc))
    _finish(the_run)


def resume(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."),
           project: str = ProjectOpt,
           stages: Optional[str] = typer.Option(None, help="Comma-separated subset to (re)run."),
           force: bool = typer.Option(False, help="Re-run the selected stages even if they are done."),
           in_process: bool = typer.Option(False)):
    """Continue an interrupted run (training resumes from its last checkpoint)."""
    from ..pipeline import Run, StageError, run_pipeline
    try:
        the_run = Run.open(project, name)
        console.print(f"[bold]resuming {the_run.name}[/]")
        run_pipeline(the_run, stages.split(",") if stages else None, isolate=not in_process,
                     log=console.print, force=force)
    except StageError as exc:
        fail(str(exc))
    _finish(the_run)


def _finish(the_run) -> None:
    report = the_run.dir / "report" / "report.html"
    console.print("[green]done.[/]" + (f" Report: {report}" if report.exists() else ""))


def status(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt):
    """Show the stages of a run."""
    from ..pipeline import STAGES
    from ..services import open_run
    with user_errors():
        the_run = open_run(project, name)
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


def report(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt,
           open_browser: bool = typer.Option(False, "--open", help="Open the HTML report.")):
    """(Re)build the report of a run: what the agent learned, its level, and the improvement."""
    from ..report.build import build_report
    from ..services import open_run
    with user_errors():
        the_run = open_run(project, name)
    paths = build_report(the_run.dir)
    console.print(f"[green]report:[/] {paths['html']}\n[dim]{paths['md']}\n{paths['json']}[/]")
    console.print(paths["md"].read_text(encoding="utf-8"))
    if open_browser:
        webbrowser.open(paths["html"].as_uri())


def compare(runs: list[str] = typer.Argument(..., help="Two or more run names (or paths to run folders)."),
            project: str = ProjectOpt,
            out: Optional[str] = typer.Option(None, help="Also write compare.json / compare.md here.")):
    """Compare runs: seed studies (mean ± spread) and ablations (which config keys differ)."""
    from ..report.compare import compare_runs, render_markdown
    from ..services import run_dirs
    cfg = get_cfg(project)
    with user_errors():
        dirs = run_dirs(cfg, runs)
    result = compare_runs(dirs)
    text = render_markdown(result)
    console.print(text)
    if out:
        target = Path(out)
        target.mkdir(parents=True, exist_ok=True)
        (target / "compare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (target / "compare.md").write_text(text, encoding="utf-8")
        console.print(f"[dim]written to {target}[/]")


def export(name: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt,
           out: Optional[str] = typer.Option(None, help="Output directory (default: runs/<run>/model)."),
           checkpoint: Optional[str] = typer.Option(None, help="Adapter dir to export (default: final)."),
           push_to_hub: Optional[str] = typer.Option(None, help="Also upload to this Hugging Face repo id."),
           public: bool = typer.Option(False, help="Make the Hub repo public.")):
    """Merge the trained LoRA into the model weights and save (optionally push) it."""
    from ..services import export_adapter, open_run
    from ..train.export import export_model
    with user_errors():
        the_run = open_run(project, name)
        adapter = export_adapter(the_run, checkpoint)
    target = Path(out) if out else the_run.dir / "model"
    from ..agents import load_agent
    from ..serve import detect_tool_format
    fmt, _ = detect_tool_format(the_run.state["policy_base"], the_run.cfg.model.tool_parser,
                                load_agent(the_run.cfg).tool_schemas(), the_run.cfg.chat_template_kwargs())
    with console.status("merging adapter..."):
        export_model(the_run.state["policy_base"], adapter, target, push_to_hub, private=not public, tool_format=fmt)
    console.print(f"[green]model saved to {target}[/]" + (f" and pushed to {push_to_hub}" if push_to_hub else ""))


def failures(run: Optional[str] = typer.Argument(None, help="Run name (default: latest)."), project: str = ProjectOpt,
             label: str = typer.Option("final", help="baseline, final, warmup or step-N."),
             file: Optional[str] = typer.Option(None, "--file", help="A *.trajectories.jsonl file instead of a run."),
             task: Optional[str] = typer.Option(None, "--task", "-t", help="Only this task.")):
    """Why did the attempts fail? Rule-based categories (looping, out of turns, tool errors, near miss...)."""
    from ..agent.loop import read_jsonl
    from ..eval.failures import ADVICE, classify, failure_summary
    if file:
        path = Path(file)
    else:
        from ..services import open_run
        with user_errors():
            the_run = open_run(project, run)
        path = the_run.dir / "eval" / f"{label}.trajectories.jsonl"
    trajectories = [t for t in read_jsonl(path) if not task or t.task_id == task]
    if not trajectories:
        fail(f"no trajectories in {path}")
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

