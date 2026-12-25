"""Trust the tasks: validate, audit, and the `forge tasks` group."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.table import Table

from ._common import ProjectOpt, SetOpt, console, fail, get_cfg, user_errors


def validate(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
             split: Optional[str] = typer.Option(None, help="Only 'train' or 'test'."),
             task: Optional[list[str]] = typer.Option(None, "--task", "-t", help="Only these task ids."),
             no_docker: bool = typer.Option(False, "--no-docker", help="Static checks only (fast, no containers)."),
             no_cache: bool = typer.Option(False, "--no-cache", help="Re-run every Docker check."),
             harbor: bool = typer.Option(False, "--harbor", help="Also check that Harbor reads and lints each "
                                         "task like forge (needs: pip install harbor)."),
             harbor_run: bool = typer.Option(False, "--harbor-run", help="Also run Harbor's oracle and nop agents "
                                             "with Harbor's harness (implies --harbor; slow)."),
             as_json: bool = typer.Option(False, "--json", help="Print the full report as JSON.")):
    """Check every task: layout, image build, oracle passes, doing nothing fails, no leaks, no train/test overlap."""
    from ..env.docker import docker_available
    from ..tasks.validate import validate_tasks
    cfg = get_cfg(project, overrides)
    if no_cache:
        cfg.validation.use_cache = False
    if not no_docker:
        ok, detail = docker_available(cfg.sandbox.docker_bin)
        if not ok:
            fail(f"Docker is not available ({detail}). Start Docker or use --no-docker for static checks.")
    splits = (split,) if split else ("train", "test")
    if split and split not in ("train", "test"):
        fail("--split must be train or test")
    with console.status("validating tasks (building images, running oracles)..."):
        report = validate_tasks(cfg, splits=splits, docker=not no_docker, only=set(task) if task else None)
    if harbor or harbor_run:
        _harbor_checks(cfg, report, run=harbor_run)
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
        nop = "-" if item.nop_reward is None else f"{round(item.nop_reward, 2):g}"
        notes = "; ".join(item.reasons or item.warnings)[:200] + (" (cached)" if item.cached else "")
        table.add_row(item.split, item.task_id, f"[{colors[item.status]}]{item.status}[/]", oracle, nop, notes)
    console.print(table)
    for error in report.load_errors:
        console.print(f"[red]unreadable task[/] {error['path']}: {error['message']}")
    counts = report.counts()
    console.print("  ".join(f"{s}: {c['valid']} valid, {c['invalid']} invalid, {c['unverified']} unverified"
                            for s, c in counts.items()))
    console.print(f"[dim]full report: {out}[/]")
    from ..services import load_tasks
    from ..tasks.splits import split_issues
    for issue in split_issues(load_tasks(cfg, "train"), load_tasks(cfg, "test")):
        console.print(f"[yellow]split:[/] {issue}")
    if any(t.status == "invalid" for t in report.tasks) or report.load_errors:
        raise typer.Exit(1)



def _harbor_checks(cfg: Any, report: Any, run: bool) -> None:
    """Add Harbor's view of every validated task to the report (a failed check makes the task invalid)."""
    from ..services import load_tasks
    from ..tasks.harbor import HarborMissing, read_and_lint, run_checks
    from ..tasks.validate import FAIL, INVALID
    tasks = {(t.split, t.id): t for split in ("train", "test") for t in load_tasks(cfg, split)}
    allowed = set(cfg.validation.harbor_allow_lint)
    try:
        with console.status("checking the tasks with Harbor ..."):
            for record in report.tasks:
                task = tasks.get((record.split, record.task_id))
                if task is None:
                    continue
                found = read_and_lint(task, allowed)
                if run and not any(c.status == FAIL for c in found):
                    found += run_checks(task)
                record.checks.extend(found)
                if any(c.status == FAIL for c in found):
                    record.status = INVALID
    except HarborMissing as exc:
        fail(str(exc))


def audit(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
          split: Optional[str] = typer.Option(None, help="train or test (default both)."),
          task: Optional[list[str]] = typer.Option(None, "--task", "-t", help="Only these tasks."),
          probe: Optional[list[str]] = typer.Option(None, "--probe", help="Only these probes (repeatable)."),
          as_json: bool = typer.Option(False, "--json")):
    """Try to pass each task's tests WITHOUT solving it (empty outputs, junk, wiped workdir, fake reward...).
    A task whose tests a non-solution passes will teach the model that shortcut: fix it before training."""
    from ..services import load_tasks, require_docker
    from ..tasks.audit import PROBES, audit_tasks, save_audit
    cfg = get_cfg(project, overrides)
    probes = tuple(probe) if probe else PROBES
    unknown = [p for p in probes if p not in PROBES]
    if unknown:
        fail(f"unknown probe(s) {', '.join(unknown)}; available: {', '.join(PROBES)}")
    with user_errors():
        require_docker(cfg, "forge audit needs Docker")
        tasks = load_tasks(cfg, split, task)
    if not tasks:
        fail("no tasks to audit")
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
            if name == "mutants":
                caught = sum(1 for m in item.mutants if m.reward is not None and not m.survived)
                total = len(item.mutants)
                color = "red" if any(m.survived for m in item.mutants) else (
                    "yellow" if caught < total else "green")
                cells.append(f"[{color}]{caught}/{total} caught[/]" if total else "-")
                continue
            result = by_probe.get(name)
            if result is None or result.reward is None:
                cells.append("-")
            else:
                color = "red" if result.reward >= cfg.audit.weak_threshold else (
                    "yellow" if result.reward > cfg.audit.partial_threshold else "green")
                cells.append(f"[{color}]{result.reward:.2f}[/]")
        notes = "; ".join([*([item.error] if item.error else []), *item.notes,
                           *(f"{p.probe}: {p.detail}" for p in item.probes if p.detail and not p.survived)])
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
    covered = [r for r in results if r.coverage]
    if covered:
        cov = Table(title="mutation coverage", header_style="bold")
        for column in ("task", "score", "by milestone (caught/mutants)", "no mutant for", "requirements not caught"):
            cov.add_column(column, overflow="fold")
        for item in sorted(covered, key=lambda r: r.task_id):
            c = item.coverage or {}
            score = "-" if c["score"] is None else f"{c['score']:.0%} ({c['caught']}/{c['ran']})"
            per = ", ".join(f"{m} {v['caught']}/{v['mutants']}" for m, v in c["by_milestone"].items()) or "-"
            missed = [r["requirement"] for r in c["requirements"] if r["caught"] is False]
            cov.add_row(item.task_id, score, per, ", ".join(c["uncovered"]) or "-", "; ".join(missed) or "-")
        console.print(cov)
    if any(m.survived for r in results for m in r.mutants):
        console.print("[red]a surviving mutant is a mistake or a trick the tests no longer catch: see the "
                      "notes, fix the tests, and keep the mutant[/]")


tasks_app = typer.Typer(no_args_is_help=True, help="Create, import and inspect tasks.")


@tasks_app.command("new")
def tasks_new(name: str = typer.Argument(..., help="Folder name, e.g. fix-nginx-config."),
              split: str = typer.Option("train", help="train or test."),
              category: str = typer.Option("general"), difficulty: str = typer.Option("medium"),
              project: str = ProjectOpt):
    """Create a task folder (Harbor layout) with every file in place and TODOs to fill in."""
    from ..tasks.tools import TaskToolError, scaffold_task
    cfg = get_cfg(project)
    if split not in ("train", "test"):
        fail("--split must be train or test")
    other = cfg.test_dir if split == "train" else cfg.train_dir
    if (other / name).exists():
        fail(f"{name} already exists in the other split; a task is never in both")
    try:
        path = scaffold_task(cfg.train_dir if split == "train" else cfg.test_dir, name, category=category,
                             difficulty=difficulty)
    except TaskToolError as exc:
        fail(str(exc))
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
    from ..tasks.tools import TaskToolError, pull_tasks
    cfg = get_cfg(project)
    tasks_root = cfg.train_dir.parent
    if cfg.test_dir.parent != tasks_root:
        fail("tasks pull needs tasks/train and tasks/test under the same folder (paths.train_tasks / test_tasks)")
    try:
        with console.status(f"reading tasks from {source} ..."):
            result = pull_tasks(source, tasks_root, split=split, test_fraction=test_fraction, seed=seed,
                                subdir=path, ref=ref, include=include, categories=category, limit=limit,
                                overwrite=overwrite, dry_run=dry_run)
    except TaskToolError as exc:
        fail(str(exc))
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


@tasks_app.command("variants")
def tasks_variants(task: Optional[list[str]] = typer.Option(None, "--task", "-t",
                                                           help="Only this training task (repeatable)."),
                   project: str = ProjectOpt,
                   out: Optional[str] = typer.Option(None, help="Where to write them (default: tasks/train)."),
                   overwrite: bool = typer.Option(False, help="Rewrite variants that already exist."),
                   dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be written.")):
    """Make training variants that start at a later milestone, from solution/steps/ (one per milestone)."""
    from ..services import load_tasks
    from ..tasks.tools import TaskToolError
    from ..tasks.variants import SEPARATOR, make_variants
    cfg = get_cfg(project)
    with user_errors():
        tasks = load_tasks(cfg, "train", task)
    if task:
        missing = sorted(set(task) - {t.id for t in tasks})
        if missing:
            fail(f"not training tasks here: {', '.join(missing)} (variants are never made from test tasks)")
    sources = [t for t in tasks if len(t.milestones) > 1 and SEPARATOR not in t.path.name and not t.generated]
    if not sources:
        fail("no training task declares two or more forge_milestones with solution/steps/")
    target = Path(out).expanduser() if out else cfg.train_dir
    verb, made = ("would write" if dry_run else "wrote"), 0
    for source in sources:
        try:
            result = make_variants(source, target, overwrite=overwrite, dry_run=dry_run)
        except TaskToolError as exc:
            console.print(f"[red]skipped[/] {exc}")
            continue
        made += len(result.created)
        for name in result.created:
            console.print(f"{verb} {target / name}")
        for name in result.skipped:
            console.print(f"[yellow]exists[/] {name} (use --overwrite after changing {source.id})")
    if made and not dry_run:
        console.print("next: forge validate (each variant must pass its earlier milestones untouched). Variants "
                      "are generated: keep them out of git, e.g. 'tasks/train/*@*/' in .gitignore")


@tasks_app.command("bugfixes")
def tasks_bugfixes(task: Optional[list[str]] = typer.Option(None, "--task", "-t",
                                                           help="Only this training task (repeatable)."),
                   mutant: Optional[list[str]] = typer.Option(None, "--mutant", "-m",
                                                             help="Only this mutant (repeatable; needs one --task)."),
                   hint: bool = typer.Option(True, "--hint/--no-hint",
                                             help="Put the mutant's requirement lines in the bug report."),
                   project: str = ProjectOpt,
                   out: Optional[str] = typer.Option(None, help="Where to write them (default: tasks/train)."),
                   overwrite: bool = typer.Option(False, help="Rewrite bug-fix tasks that already exist."),
                   dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be written.")):
    """Make one bug-fix training task per mutant: the finished task with that mistake put back in."""
    from ..services import load_tasks
    from ..tasks.bugfixes import make_bugfixes
    from ..tasks.tools import TaskToolError
    cfg = get_cfg(project)
    with user_errors():
        tasks = load_tasks(cfg, "train", task)
    if task:
        missing = sorted(set(task) - {t.id for t in tasks})
        if missing:
            fail(f"not training tasks here: {', '.join(missing)} (bug-fix tasks are never made from test tasks)")
    if mutant and len(task or []) != 1:
        fail("--mutant needs exactly one --task")
    sources = [t for t in tasks if t.mutants and t.milestones and not t.generated]
    if not sources:
        fail("no training task has forge_milestones and solution/mutants/")
    target = Path(out).expanduser() if out else cfg.train_dir
    verb, made = ("would write" if dry_run else "wrote"), 0
    for source in sources:
        try:
            result = make_bugfixes(source, target, hint=hint, mutants=mutant, overwrite=overwrite, dry_run=dry_run)
        except TaskToolError as exc:
            console.print(f"[red]skipped[/] {exc}")
            continue
        made += len(result.created)
        for name in result.created:
            console.print(f"{verb} {target / name}")
        for name in result.skipped:
            console.print(f"[yellow]exists[/] {name} (use --overwrite after changing {source.id})")
        for reason in result.ignored:
            console.print(f"[dim]not a bug-fix task: {source.id} {reason}[/]")
    if made and not dry_run:
        console.print("next: forge validate (the untouched image must fail the broken milestones and pass the "
                      "ones before them). Bug-fix tasks are generated: keep them out of git, e.g. "
                      "'tasks/train/*~*/' in .gitignore")


@tasks_app.command("stats")
def tasks_stats(project: str = ProjectOpt, as_json: bool = typer.Option(False, "--json")):
    """How many tasks per split, category, difficulty and validation status."""
    from ..tasks.tools import task_stats
    cfg = get_cfg(project)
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
                "separate_verifier", "agent_timeout_sec_median", "tiers", "domain_combinations",
                "with_milestones", "variants", "bugfixes", "mutants", "tasks_without_mutants", "milestones_without_mutants"):
        table.add_row(key.replace("_", " "), fmt(stats["train"][key]), fmt(stats["test"][key]))
    console.print(table)
    for issue in stats["split_issues"]:
        console.print(f"[yellow]split:[/] {issue}")
    if stats["test_only_categories"]:
        console.print(f"[yellow]test categories with no training task:[/] {', '.join(stats['test_only_categories'])} "
                      "(fine for measuring transfer; the report marks them as unseen)")
