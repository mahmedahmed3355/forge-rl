"""Verifier execution and normalized task rewards.

Only run task verifiers from trusted task packages. The subprocess is bounded by
a timeout, but production deployments should additionally use OS/container
isolation, resource limits, and a read-only task image.

Each verification runs in a throwaway COPY of the task directory, so the task
package is never mutated and concurrent rollouts of the same task cannot clobber
each other's submission file.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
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

    The verifier runs inside a temporary copy of the task directory, so the
    original package stays pristine and parallel rollouts are isolated.

    Verifiers should print a numeric reward as their final non-empty stdout line.
    Exit code zero alone is not considered success unless that line is in [0, 1].
    """
    with tempfile.TemporaryDirectory(prefix=f"forge-{task.id}-") as tmp:
        work = Path(tmp) / "task"
        shutil.copytree(task.path, work)
        answer_path = (work / task.answer_file).resolve()
        if answer is not None:
            answer_path.parent.mkdir(parents=True, exist_ok=True)
            answer_path.write_text(answer, encoding="utf-8")
        if not answer_path.is_file():
            return RewardResult(0.0, False, None, "", "", "submission file was not produced")
        env = {"FORGE_ANSWER_PATH": str(answer_path), "FORGE_TASK_ID": task.id}
        try:
            proc = run_command(task.verify_cmd, work, task.timeout_seconds, env)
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
