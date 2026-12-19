"""TerminalEnv: the bridge between Harbor tasks and TRL's GRPOTrainer.

TRL (>= 1.20) runs the multi-turn loop itself when given `environment_factory`:
for every rollout it calls `reset(**dataset_row)`, exposes the public methods
as tools (here: `run_command`), and at the end calls `get_reward()`. Tool
output tokens are masked out of the loss by TRL (`tool_mask`).

Each rollout gets its own container. Containers start lazily on the first tool
call and both tools and grading are async, so TRL runs all rollouts of a batch
concurrently.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

from ..agent import tools as agent_tools
from ..agent.hacking import is_severe, scan_commands
from ..config import ForgeConfig
from ..env.docker import ExecResult, ImageCache, SandboxError
from ..env.runtime import SandboxFactory, TaskRuntime
from ..tasks.model import Task


def make_terminal_env(tasks: dict[str, Task], cfg: ForgeConfig, *, images: ImageCache | None = None,
                      rollout_log: Path | None = None, sandbox_factory: SandboxFactory | None = None) -> type:
    """Build an environment class bound to this run's tasks (TRL instantiates it with no args)."""
    images = images or ImageCache(cfg.sandbox.docker_bin)
    log_lock = threading.Lock()
    counter = {"episodes": 0}

    def _log(record: dict[str, Any]) -> None:
        if rollout_log is None:
            return
        with log_lock:
            counter["episodes"] += 1
            record["episode"] = counter["episodes"]
            rollout_log.parent.mkdir(parents=True, exist_ok=True)
            with rollout_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    class TerminalEnv:
        def __init__(self) -> None:
            self._task: Task | None = None
            self._runtime: TaskRuntime | None = None
            self._commands: list[str] = []
            self._start_error: str | None = None
            self._lock: asyncio.Lock | None = None
            self._started_at = 0.0

        # -- TRL lifecycle -------------------------------------------------
        def reset(self, task_id: str | None = None, **_: Any) -> None:
            if self._runtime is not None:          # previous episode was not graded (e.g. crash)
                self._runtime.close_in_background()
            if task_id not in tasks:
                raise KeyError(f"unknown task_id {task_id!r} in training dataset")
            self._task = tasks[task_id]
            self._runtime = TaskRuntime(self._task, cfg, images, sandbox_factory)
            self._commands = []
            self._start_error = None
            self._lock = None
            self._started_at = time.monotonic()
            return None                             # the prompt already holds the instruction

        async def _ensure_started(self) -> bool:
            if self._lock is None:
                self._lock = asyncio.Lock()
            async with self._lock:
                if self._runtime is not None and self._runtime.sandbox is None and self._start_error is None:
                    try:
                        await self._runtime.astart()
                    except (SandboxError, OSError) as exc:
                        self._start_error = str(exc)[-1000:]
            return self._start_error is None

        async def run_command(self, command: str) -> str:
            if not await self._ensure_started():
                return f"error: the task environment failed to start: {self._start_error}"
            left = self._runtime.agent_time_left()
            if left is not None and left <= 0:
                return "error: the time limit for this task is exhausted; stop and summarise."
            self._commands.append(command)
            try:
                result: ExecResult = await self._runtime.arun_command(command)
            except (SandboxError, OSError) as exc:
                return f"error: sandbox failure: {exc}"
            return agent_tools.format_observation(result, cfg.agent.max_output_chars)

        async def get_reward(self) -> float:
            task, runtime = self._task, self._runtime
            if task is None or runtime is None:
                return 0.0
            self._runtime = None
            try:
                if not await self._ensure_started_for(runtime):
                    verdict_reward, error = 0.0, self._start_error
                    raw = None
                else:
                    verdict = await runtime.averify()
                    verdict_reward, error, raw = verdict.reward, verdict.error, verdict.raw_reward
            finally:
                try:
                    await runtime.aclose()
                except Exception:  # noqa: BLE001 - never let cleanup kill a training step
                    runtime.close_in_background()
            flags = scan_commands(self._commands)
            penalized = cfg.train.penalize_hacking and is_severe(flags)
            reward = 0.0 if penalized else verdict_reward
            _log({"task_id": task.id, "reward": reward, "verifier_reward": raw, "penalized": penalized,
                  "commands": self._commands, "turns": len(self._commands), "flags": flags, "error": error,
                  "duration_sec": round(time.monotonic() - self._started_at, 1), "time": time.time()})
            return reward

        async def _ensure_started_for(self, runtime: TaskRuntime) -> bool:
            # The model may answer without ever calling a tool: grade an untouched environment.
            if runtime.sandbox is None and self._start_error is None:
                try:
                    await runtime.astart()
                except (SandboxError, OSError) as exc:
                    self._start_error = str(exc)[-1000:]
            return self._start_error is None

    # Identical docstring => identical tool schema in training, warm-up and evaluation.
    TerminalEnv.run_command.__doc__ = agent_tools.run_command.__doc__
    return TerminalEnv
