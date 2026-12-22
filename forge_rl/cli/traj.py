"""`forge traj`: inspect and export the trajectory store."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from ._common import ProjectOpt, console, fail, get_cfg

traj_app = typer.Typer(no_args_is_help=True, help="Inspect and export the trajectory store (every attempt ever made).")


def _store_and_hashes(project: str, all_versions: bool):
    from ..replay.store import TrajectoryStore
    from ..services import task_hashes
    cfg = get_cfg(project)
    store = TrajectoryStore(cfg.trajectory_store_dir)
    return cfg, store, None if all_versions else task_hashes(cfg)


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
        fail(f"no trajectory {record_id}")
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
    from ..agents import load_agent
    from ..replay.store import export_records
    cfg, store, hashes = _store_and_hashes(project, all_versions)
    if include_test:
        console.print("[yellow]warning: exporting test-split trajectories; training on them contaminates evaluation[/]")
    rows = store.query(split=None if include_test else "train", sources=source, current_hashes=hashes,
                       include_severe=False, dedupe=True)
    records = store.load(rows)
    store.close()
    count = export_records(records, Path(out), fmt, load_agent(cfg).tool_schemas())
    console.print(f"wrote {count} {fmt} rows from {len(records)} trajectories to {out}")
