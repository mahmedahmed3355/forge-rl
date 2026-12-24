"""`forge experiment`: several runs that differ in a few settings, run and compared as one."""
from __future__ import annotations

import json
from typing import Optional

import typer
from rich.table import Table

from ._common import console, fail

experiment_app = typer.Typer(no_args_is_help=True, help="Run and compare several runs from one experiment file.")

FileArg = typer.Argument(..., help="The experiment file (YAML), e.g. experiments/first-run.yaml.")


def _load(path: str):
    from ..experiment import ExperimentError, load_experiment
    try:
        return load_experiment(path)
    except ExperimentError as exc:
        fail(str(exc))


@experiment_app.command("plan")
def plan(file: str = FileArg):
    """Show the runs, their settings and what they share, without running anything."""
    from ..config import ConfigError
    from ..experiment import shares_baseline
    exp = _load(file)
    table = Table(header_style="bold", title=f"experiment {exp.name} (project {exp.project})")
    for column in ("run", "arm", "seed", "settings"):
        table.add_column(column, overflow="fold")
    for run in exp.runs():
        try:
            exp.config(run)
        except ConfigError as exc:
            fail(f"{run.name}: {exc}")
        table.add_row(run.name, run.arm, "-" if run.seed is None else str(run.seed),
                      ", ".join(f"{k}={v}" for k, v in run.overrides.items()) or "-")
    console.print(table)
    console.print(f"stages: {', '.join(exp.stages) if exp.stages else 'all (forge run)'}")
    console.print("baseline: " + ("evaluated once and shared (the arms differ only in training settings)"
                                  if shares_baseline(exp) else "evaluated in every run"))
    for label, project in exp.held_out.items():
        console.print(f"held-out {label}: {project} (the base model once, then each final model)")
    console.print(f"summary: {exp.out_dir / 'summary.md'}")


@experiment_app.command("check")
def check(file: str = FileArg,
          no_gpu: bool = typer.Option(False, "--no-gpu", help="Do not require a GPU (a CPU smoke run).")):
    """Check this machine and the experiment before any GPU time is spent."""
    from ..experiment import preflight
    exp = _load(file)
    results = preflight(exp, require_gpu=not no_gpu)
    table = Table(header_style="bold")
    for column in ("check", "status", "detail"):
        table.add_column(column, overflow="fold")
    for item in results:
        table.add_row(item.name, "[green]ok[/]" if item.ok else "[red]no[/]", item.detail)
    console.print(table)
    if not all(item.ok for item in results):
        raise typer.Exit(1)


@experiment_app.command("run")
def run(file: str = FileArg,
        arm: Optional[list[str]] = typer.Option(None, "--arm", help="Only these arms (repeatable)."),
        no_gpu: bool = typer.Option(False, "--no-gpu", help="Do not require a GPU (a CPU smoke run)."),
        skip_check: bool = typer.Option(False, help="Do not run the checks first.")):
    """Run every arm × seed (or continue where it stopped), the held-out evaluations, and the summary."""
    from ..experiment import ExperimentError, preflight, run_experiment
    from ..pipeline import StageError
    exp = _load(file)
    if not skip_check:
        failed = [c for c in preflight(exp, require_gpu=not no_gpu) if not c.ok]
        if failed:
            for item in failed:
                console.print(f"[red]{item.name}:[/] {item.detail}")
            fail("the checks failed (forge experiment check shows all of them); nothing was started")
    try:
        run_experiment(exp, only=arm, log=console.print)
    except (ExperimentError, StageError) as exc:
        fail(f"{exc}\nrun the same command again to continue where it stopped")
    console.print((exp.out_dir / "summary.md").read_text(encoding="utf-8"))


@experiment_app.command("status")
def status(file: str = FileArg, as_json: bool = typer.Option(False, "--json")):
    """Where every run of the experiment stands, and the results so far."""
    from ..experiment import summarize_experiment, write_summary
    exp = _load(file)
    summary = summarize_experiment(exp)
    path = write_summary(exp, summary)
    if as_json:
        console.print_json(json.dumps(summary))
        return
    console.print(path.read_text(encoding="utf-8"))
