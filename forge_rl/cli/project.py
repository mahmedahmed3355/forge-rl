"""Set up and check a project: init, doctor, check-model, cleanup, version."""
from __future__ import annotations

import platform
import shutil
import sys
from importlib import resources
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from .. import __version__
from ..config import detect_gpus, pick_model_for_gpu
from ._common import ProjectOpt, SetOpt, console, fail, get_cfg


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



def doctor(project: str = ProjectOpt):
    """Check that this machine can run forge-rl."""
    from ..env.docker import docker_available
    from ..tasks.loader import load_split
    cfg = get_cfg(project)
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
        from ..agents import load_agent
        from ..reward import load_shaping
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


def check_model_cmd(model: Optional[str] = typer.Argument(None, help="HF model id or local path (default: model.name)."),
                    project: str = ProjectOpt, overrides: Optional[list[str]] = SetOpt):
    """Check that a model's chat template works with your agent's tools, TRL and the parsers (tokenizer only)."""
    from ..agents import load_agent
    from ..modelcheck import FAIL, OK, check_model
    cfg = get_cfg(project, overrides)
    name = model or cfg.model.name
    if name == "auto":
        fail("model.name is 'auto' (picked from the GPU at run time); pass a model: forge check-model Qwen/Qwen3-8B")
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



def cleanup(project: str = ProjectOpt):
    """Remove every container left behind by forge-rl."""
    from ..env.docker import cleanup_all
    cfg = get_cfg(project)
    console.print(f"removed {cleanup_all(cfg.sandbox.docker_bin)} container(s)")



def version():
    """Print the forge-rl version."""
    console.print(__version__)
