"""Discover and load tasks from a split directory (tasks/train or tasks/eval).

A Task bundles everything the harness and reward layer need to run one problem.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Task:
    id: str
    domain: str
    difficulty: str
    split: str
    path: Path
    instruction: str      # contents of instruction.md
    verify_cmd: str       # from task.toml
    oracle_cmd: str | None


def load_tasks(split_dir: str) -> List[Task]:
    """Return every task under `split_dir`.

    TODO (you):
      - iterate the subfolders of split_dir
      - parse each task.toml (tomllib / tomli)
      - read instruction.md
      - build and return a list of Task
    """
    raise NotImplementedError
