"""Verifier execution and normalized task rewards.

Only run task verifiers from trusted task packages. The subprocess is bounded by
a timeout, but production deployments should additionally use OS/container
isolation, resource limits, and a read-only task image.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .task_loader import Task


@dataclass(frozen=True, slots=True)
class RewardResult:
    reward: float
    passed: bool
    returncode: int | None
    stdout: str
    stderr: str
    error: str | None = None


def run_command(command: str, cwd: Path, timeout: int, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        command, cwd=cwd, env=merged_env, shell=True, executable="/bin/bash",
        text=True, capture_output=True, timeout=timeout, check=False,
    )


def compute_reward(task: Task, answer: str | None = None) -> RewardResult:
    """Write a model completion and run the task's declared verifier.

    Verifiers should print a numeric reward as their final non-empty stdout line.
    Exit code zero alone is not considered success unless that line is in [0, 1].
    """
    if answer is not None:
        task.answer_path.parent.mkdir(parents=True, exist_ok=True)
        task.answer_path.write_text(answer, encoding="utf-8")
    if not task.answer_path.is_file():
        return RewardResult(0.0, False, None, "", "", "submission file was not produced")
    env = {"FORGE_ANSWER_PATH": str(task.answer_path), "FORGE_TASK_ID": task.id}
    try:
        proc = run_command(task.verify_cmd, task.path, task.timeout_seconds, env)
    except subprocess.TimeoutExpired as exc:
        return RewardResult(0.0, False, None, exc.stdout or "", exc.stderr or "", "verifier timed out")
    except OSError as exc:
        return RewardResult(0.0, False, None, "", "", str(exc))

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    try:
        reward = float(lines[-1]) if lines else 0.0
    except ValueError:
        reward = 0.0
    if not 0.0 <= reward <= 1.0:
        reward = 0.0
    passed = proc.returncode == 0 and reward >= 1.0
    return RewardResult(reward if passed else 0.0, passed, proc.returncode,
                        proc.stdout, proc.stderr,
                        None if passed else "verifier did not report a passing reward")
