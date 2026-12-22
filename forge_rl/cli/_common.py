"""Shared CLI pieces: the console, common options, config loading and error exits."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import NoReturn, Optional

import typer
from rich.console import Console

from ..config import ConfigError, ForgeConfig, load_config, merge_overrides
from ..services import ServiceError

console = Console()

ProjectOpt = typer.Option(".", "--project", "-p", help="Project directory (contains forge.yaml and tasks/).")
SetOpt = typer.Option(None, "--set", "-s", help="Override a config value, e.g. -s train.max_steps=50 (repeatable).")


def get_cfg(project: str, overrides: Optional[list[str]] = None) -> ForgeConfig:
    try:
        return load_config(project, merge_overrides(overrides or []))
    except ConfigError as exc:
        console.print(f"[red]config error:[/] {exc}")
        raise typer.Exit(2) from exc


def fail(message: str, code: int = 1) -> NoReturn:
    console.print(f"[red]error:[/] {message}")
    raise typer.Exit(code)


@contextmanager
def user_errors(suffix: str = "") -> Iterator[None]:
    """Turn a ServiceError into a clean `error: ...` exit."""
    try:
        yield
    except ServiceError as exc:
        fail(f"{exc}{suffix}")
