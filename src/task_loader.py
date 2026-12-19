"""Load and validate Forge-RL task packages.

Task directories are intentionally self-contained. Commands are executed with the
task directory as their working directory; never trust task packages from unknown
sources because their verifier/oracle commands are executable code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from typing import Iterable


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    domain: str
    difficulty: str
    split: str
    path: Path
    instruction: str
    verify_cmd: str
    oracle_cmd: str | None = None
    answer_file: str = "submission.txt"
    timeout_seconds: int = 300

    @property
    def answer_path(self) -> Path:
        return (self.path / self.answer_file).resolve()


def _required_string(data: dict, key: str, task_dir: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{task_dir}: {key!r} must be a non-empty string")
    return value.strip()


def load_task(task_dir: str | Path, expected_split: str | None = None) -> Task:
    path = Path(task_dir).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Task directory does not exist: {path}")
    manifest = path / "task.toml"
    instruction_file = path / "instruction.md"
    if not manifest.is_file() or not instruction_file.is_file():
        raise ValueError(f"{path}: expected task.toml and instruction.md")

    with manifest.open("rb") as handle:
        data = tomllib.load(handle)
    task_id = _required_string(data, "id", path)
    domain = _required_string(data, "domain", path)
    difficulty = _required_string(data, "difficulty", path)
    split = _required_string(data, "split", path)
    verify_cmd = _required_string(data, "verify_cmd", path)
    oracle_cmd = data.get("oracle_cmd")
    if oracle_cmd is not None and (not isinstance(oracle_cmd, str) or not oracle_cmd.strip()):
        raise ValueError(f"{path}: oracle_cmd must be a non-empty string when provided")
    if expected_split and split != expected_split:
        raise ValueError(f"{path}: split is {split!r}, expected {expected_split!r}")

    answer_file = data.get("answer_file", "submission.txt")
    if not isinstance(answer_file, str) or not answer_file.strip():
        raise ValueError(f"{path}: answer_file must be a non-empty relative path")
    answer_rel = Path(answer_file)
    if answer_rel.is_absolute() or ".." in answer_rel.parts:
        raise ValueError(f"{path}: answer_file must stay inside the task directory")
    timeout = data.get("timeout_seconds", 300)
    if not isinstance(timeout, int) or timeout <= 0:
        raise ValueError(f"{path}: timeout_seconds must be a positive integer")

    instruction = instruction_file.read_text(encoding="utf-8").strip()
    if not instruction:
        raise ValueError(f"{path}: instruction.md cannot be empty")
    return Task(task_id, domain, difficulty, split, path, instruction,
                verify_cmd.strip(), oracle_cmd.strip() if oracle_cmd else None,
                answer_file, timeout)


def load_tasks(split_dir: str | Path, expected_split: str | None = None) -> list[Task]:
    root = Path(split_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Task split directory does not exist: {root}")
    tasks: list[Task] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            tasks.append(load_task(child, expected_split=expected_split))
    ids = [task.id for task in tasks]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise ValueError(f"Duplicate task ids in {root}: {', '.join(duplicates)}")
    return tasks
