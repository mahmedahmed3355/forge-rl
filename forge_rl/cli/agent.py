"""Run and train the agent: eval, try, serve, collect, and the `forge learn` group."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from ._common import ProjectOpt, SetOpt, console, fail, get_cfg, user_errors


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
    from ..eval.evaluate import evaluate
    from ..services import select_policy, usable_tasks
    cfg = get_cfg(project, overrides)
    with user_errors():
        tasks = usable_tasks(cfg, split, skip_validation)
        policy, _ = select_policy(cfg, project=project, endpoint=endpoint, endpoint_model=endpoint_model,
                                  api_key_env=api_key_env, model=model, adapter=adapter)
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
    from ..agent.loop import run_episodes
    from ..services import find_task, select_policy
    cfg = get_cfg(project, overrides)
    temp = cfg.eval.temperature if temperature is None else temperature
    with user_errors():
        found = find_task(cfg, task_id, split)
        policy, _ = select_policy(cfg, project=project, endpoint=endpoint, endpoint_model=endpoint_model,
                                  api_key_env=api_key_env, model=model, adapter=adapter, run=run, temperature=temp)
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


def serve(run: Optional[str] = typer.Argument(None, help="Run whose trained agent to serve (default: latest)."),
          project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
          model: Optional[str] = typer.Option(None, help="Serve this model instead of a run's result."),
          adapter: Optional[str] = typer.Option(None, help="LoRA adapter on top of --model."),
          host: str = typer.Option("0.0.0.0"), port: int = typer.Option(8000),
          name: str = typer.Option("forge-agent", help="Model name clients ask for."),
          dry_run: bool = typer.Option(False, "--dry-run", help="Only print the command and write agent.json.")):
    """Serve a trained agent with vLLM (right tool-call parser) and write its prompt + tools to agent.json."""
    import os

    from ..agents import load_agent
    from ..serve import agent_spec, detect_tool_format, format_command, pick_lora_rank, vllm_command
    from ..services import open_run, trained_model
    cfg = get_cfg(project, overrides)
    out_dir = Path.cwd()
    if model:
        base, lora = model, adapter
    else:
        with user_errors("; or pass --model"):
            the_run = open_run(project, run)
        with user_errors():
            base, lora = trained_model(the_run, for_serving=True)
        out_dir = the_run.dir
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
        fail("vllm is not installed: pip install 'terminal-forge-rl[vllm]' (or run the command above elsewhere)")
    os.execvp(command[0], command)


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
    from ..learn import LearnError, training_tasks
    from ..learn import collect as run_collect
    from ..services import select_policy
    cfg = get_cfg(project, overrides)
    try:
        tasks = training_tasks(cfg, allow_unvalidated)
    except LearnError as exc:
        fail(str(exc))
    if task:
        tasks = [t for t in tasks if t.id in set(task)]
    with user_errors():
        policy, source = select_policy(cfg, project=project, endpoint=endpoint, endpoint_model=endpoint_model,
                                       api_key_env=api_key_env, model=model, adapter=adapter, teacher=teacher,
                                       temperature=cfg.agent.temperature)
    try:
        summary = run_collect(cfg, policy, tasks, attempts=attempts or cfg.warmup.attempts_per_task, source=source,
                              log=console.print)
    except LearnError as exc:
        fail(str(exc))
    finally:
        policy.close()
    console.print(f"stored as run [bold]{summary['run']}[/] (source {source}); next: forge learn sft  or  forge learn dpo")


learn_app = typer.Typer(no_args_is_help=True,
                        help="Train an adapter from the trajectory store (training split only): sft or dpo.")


def _learn(method: str, project: str, overrides: Optional[list[str]], model: Optional[str], out: Optional[str],
           source: Optional[list[str]], max_per_task: Optional[int], merge: bool, dry_run: bool) -> None:
    import time as _time

    from ..config import resolve_auto_model
    from ..learn import LearnError, dpo_dataset, learn_dpo, learn_sft, sft_dataset
    cfg = get_cfg(project, overrides)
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
        from ..train.sft import merge_adapter
        console.print(f"merging model.adapter {cfg.model.adapter} into {base} ...")
        base = str(merge_adapter(base, Path(cfg.model.adapter), out_dir / "start-model"))
    try:
        fn = learn_sft if method == "sft" else learn_dpo
        summary = fn(cfg, base, out_dir, sources=source, max_per_task=max_per_task, merge=merge, log=console.print)
    except LearnError as exc:
        fail(str(exc))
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



def import_cmd(sources: list[str] = typer.Argument(..., help="Files (.jsonl/.json/.parquet), folders of them, or a "
                                                         "Hugging Face dataset id (name or name:split)."),
               out: str = typer.Option(..., "--out", "-o", help="The JSONL file to write (warmup.data)."),
               fmt: str = typer.Option("terminus-2", "--format", help="The trajectory format of the sources."),
               against: Optional[list[str]] = typer.Option(None, "--against", help="Task folders that must not leak "
                                                           "in (repeatable): every benchmark you will report on."),
               threshold: float = typer.Option(0.5, help="Share of a task's word 8-grams that counts as a leak."),
               max_turns: int = typer.Option(32, help="Drop trajectories with more commands."),
               allow_unfinished: bool = typer.Option(False, help="Keep trajectories never marked complete."),
               min_reward: Optional[float] = typer.Option(None, help="Keep rows whose reward/score/success field "
                                                          "is at least this (rows without one are dropped)."),
               limit: Optional[int] = typer.Option(None, help="Stop after this many kept trajectories.")):
    """Turn another agent's trajectories into warm-up (SFT) rows, minus anything that overlaps your benchmarks."""
    from ..importers import Guard, ImportProblem, ImportReport, import_rows, read_rows
    if not against:
        console.print("[yellow]warning:[/] no --against folders: nothing is checked for overlap with your "
                      "benchmarks")
    guard = Guard.from_folders(against or [], threshold=threshold)
    if against:
        console.print(f"checking for overlap with {len(guard.tasks)} task(s) in {', '.join(against)}")
    report = ImportReport()
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for source in sources:
                for row in import_rows(read_rows(source), fmt=fmt, guard=guard, max_turns=max_turns,
                                       require_complete=not allow_unfinished, min_reward=min_reward,
                                       limit=limit, report=report):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except ImportProblem as exc:
        tmp.unlink(missing_ok=True)
        fail(str(exc))
    tmp.replace(target)
    summary = report.to_dict()
    (target.with_suffix(".report.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(f"read {summary['read']}, kept [green]{summary['kept']}[/] -> {target}")
    for reason, count in summary["dropped"].items():
        console.print(f"  dropped {count}: {reason}")
    for task, count in summary["contaminated_by_task"].items():
        console.print(f"  [red]overlap[/] {task}: {count}")
    console.print(f"[dim]report: {target.with_suffix('.report.json')}; train on it with "
                  f"-s warmup.data={target}[/]")


def serve_mcp(project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt,
              split: str = typer.Option("test", help="Which tasks to offer: test or train."),
              task: Optional[list[str]] = typer.Option(None, "--task", "-t", help="Only this task (repeatable)."),
              name: str = typer.Option("external", help="The agent's name in the record and in results "
                                                         "(e.g. claude-code)."),
              max_sessions: int = typer.Option(2, help="Open sessions at once."),
              max_calls: int = typer.Option(300, help="Tool calls per session (agent.max_turns for forge's own "
                                                       "agent)."),
              record: Optional[str] = typer.Option(None, help="Where graded attempts go (default: "
                                                              ".forge/mcp/<name>.jsonl).")):
    """Offer the project's tasks over MCP (stdio): any agent works in forge's sandbox and forge grades it."""
    import sys

    from ..mcp_server import Sessions, serve
    from ..services import load_tasks
    if split not in ("test", "train"):
        fail("--split is test or train")
    cfg = get_cfg(project, [*(overrides or []), f"agent.max_turns={max_calls}"])
    with user_errors():
        tasks = load_tasks(cfg, split, task)
    if not tasks:
        fail(f"no {split} tasks" + (f" named {', '.join(task)}" if task else ""))
    path = Path(record).expanduser() if record else cfg.cache_dir / "mcp" / f"{name}.jsonl"
    print(f"[forge] serve-mcp: {len(tasks)} {split} task(s) for {name!r}; attempts go to {path}", file=sys.stderr)
    serve(Sessions(cfg, tasks, name=name, record=path, max_sessions=max_sessions))
