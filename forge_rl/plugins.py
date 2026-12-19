"""Load user extensions (agents, tools, reward shaping) without forking forge-rl.

A plugin is referenced in forge.yaml either by import path or by entry-point name:

    agent:
      type: my_agents.coder:CoderAgent          # import path "module:attribute"
      tools: [run_command, my_agents.tools:run_tests]
    reward:
      shaping: [my_agents.rewards:fewer_turns]

or, for an installed package that declares entry points in its pyproject.toml,

    [project.entry-points."forge_rl.agents"]
    coder = "my_agents.coder:CoderAgent"

simply `agent: {type: coder}`. The project directory is put on sys.path, so a
`plugins.py` next to forge.yaml works too (`type: plugins:CoderAgent`).
"""
from __future__ import annotations

import importlib
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

GROUPS = ("forge_rl.agents", "forge_rl.tools", "forge_rl.rewards")


class PluginError(ValueError):
    pass


def add_project_path(project_dir: str | Path) -> None:
    path = str(Path(project_dir).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


def load_object(spec: str, group: str) -> Any:
    """`module.sub:attr.inner` import path, or the name of an entry point in `group`."""
    if ":" in spec:
        module_name, _, attr = spec.partition(":")
        try:
            obj: Any = importlib.import_module(module_name)
        except ImportError as exc:
            raise PluginError(f"cannot import '{module_name}' for {spec!r}: {exc}") from exc
        for part in attr.split("."):
            if not hasattr(obj, part):
                raise PluginError(f"'{module_name}' has no attribute '{attr}' ({spec!r})")
            obj = getattr(obj, part)
        return obj
    for entry in metadata.entry_points(group=group):
        if entry.name == spec:
            try:
                return entry.load()
            except Exception as exc:
                raise PluginError(f"entry point {group}:{spec} failed to load: {exc}") from exc
    available = sorted(e.name for e in metadata.entry_points(group=group))
    raise PluginError(f"unknown {group.split('.')[-1][:-1]} {spec!r}: use 'module:attribute'"
                      + (f" or one of the installed plugins: {', '.join(available)}" if available else ""))
