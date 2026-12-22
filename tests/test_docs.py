"""The documentation only shows `forge` commands and options that exist.

Docs in two languages drift from the code; this keeps every command line in README.md and docs/*.md
(fenced code blocks and inline code) in step with the CLI.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import typer

from forge_rl.cli import app

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "examples").rglob("*.md")])
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_INLINE = re.compile(r"`([^`\n]+)`")
_COMMAND = re.compile(r"(?:^|[\s;&|(`$])forge((?:\s+[A-Za-z-][\w-]*)+)([^;&|#\n]*)")
GLOBAL_OPTIONS = {"--help", "--version"}


def _code(text: str) -> list[str]:
    blocks = _FENCE.findall(text)
    rest = _FENCE.sub("", text)
    lines = [line for block in blocks for line in block.splitlines()]
    return lines + _INLINE.findall(rest)


def _command_lines() -> list[tuple[str, str]]:
    found = []
    for path in DOCS:
        for line in _code(path.read_text(encoding="utf-8")):
            for match in _COMMAND.finditer(line):
                found.append((path.relative_to(ROOT).as_posix(), "forge" + match.group(1) + match.group(2)))
    return found


def _is_group(command: object) -> bool:
    return hasattr(command, "commands")          # Typer vendors click: no isinstance checks


def _resolve(root: object, words: list[str]) -> tuple[object | None, list[str]]:
    command = root
    used: list[str] = []
    for word in words:
        if _is_group(command) and word in command.commands:  # type: ignore[attr-defined]
            command = command.commands[word]
            used.append(word)
        else:
            break
    return (command if used else None), used


ROOT_COMMAND = typer.main.get_command(app)
LINES = _command_lines()


def test_docs_mention_commands():
    assert len(LINES) > 40                     # the scan itself works


@pytest.mark.parametrize(("doc", "line"), LINES, ids=[f"{d}:{line[:50]}" for d, line in LINES])
def test_documented_command_exists(doc, line):
    words = line.split()[1:]
    names = [w for w in words if re.fullmatch(r"[a-z][\w-]*", w)]
    if not names:
        assert set(re.findall(r"--[a-z][\w-]*", line)) <= GLOBAL_OPTIONS, f"{doc}: `{line}`"
        return
    command, used = _resolve(ROOT_COMMAND, names[:2])
    assert command is not None, f"{doc}: `{line}` is not a forge command"
    if _is_group(command):
        assert len(used) == 2 or not names[1:2], f"{doc}: `{line}`: unknown sub-command"
    options = {opt for param in command.params for opt in (*param.opts, *param.secondary_opts)}
    for option in re.findall(r"(?<![\w-])(--[a-z][\w-]*)", line):
        assert option in options | GLOBAL_OPTIONS, f"{doc}: `{line}`: {option} is not an option of forge {' '.join(used)}"
