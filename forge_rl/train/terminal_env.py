"""TerminalEnv: the bridge between Harbor tasks and TRL's GRPOTrainer.

TRL (>= 1.20) runs the multi-turn loop itself when given `environment_factory`:
for every rollout it calls `reset(**dataset_row)`, exposes the public methods
as tools, and at the end calls `get_reward()`. Tool-output tokens are masked
out of the loss by TRL (`tool_mask`).

The tool methods are generated from the tool registry (`agent.tools` in the
config), with the same names, signatures and docstrings the evaluation loop
uses. Each rollout gets its own container; containers start lazily on the first
tool call, and tools and grading are async, so TRL runs all rollouts of a batch
concurrently. The reward comes from `forge_rl.reward.score`, the same policy
evaluation uses.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import threading
import time
from pathlib import Path
from typing import Any

from ..agent import tools as agent_tools
from ..agent.context import ObservationBudget
from ..agent.hacking import scan_commands
from ..config import ForgeConfig
from ..env.docker import ImageCache, SandboxError
from ..env.runtime import SandboxFactory, TaskRuntime
from ..reward import load_shaping, score, shaping_deltas
from ..tasks.model import Task

RESERVED = {"reset", "get_reward", "last_record"}


def _tool_method(tool: agent_tools.Tool):
    """An async method with the tool's exact signature and docstring (TRL builds the schema from them)."""
    signature = inspect.signature(tool.schema_fn)

    async def method(self, *args: Any, **kwargs: Any) -> str:
        try:
            arguments = signature.bind(*args, **kwargs).arguments
        except TypeError as exc:                # wrong arguments from the model: tell it, run nothing
            return f"error: {exc}"
        return await self._call_tool(tool, dict(arguments))

    self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    method.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[self_param, *signature.parameters.values()])
    method.__annotations__ = dict(tool.schema_fn.__annotations__)
    method.__doc__ = tool.schema_fn.__doc__
    method.__name__ = tool.name
    method.__qualname__ = f"TerminalEnv.{tool.name}"
    return method


def make_terminal_env(tasks: dict[str, Task], cfg: ForgeConfig, *, images: ImageCache | None = None,
                      rollout_log: Path | None = None, sandbox_factory: SandboxFactory | None = None,
                      agent: Any = None, on_result: Any = None) -> type:
    """Build an environment class bound to this run's tasks (TRL instantiates it with no args)."""
    from ..agents import load_agent
    agent = agent or load_agent(cfg)
    shaping = load_shaping(cfg.reward.shaping)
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
            self._timing = {"start_sec": 0.0, "tools_sec": 0.0, "verify_sec": 0.0}
            self.last_record: dict[str, Any] | None = None   # read by the GRPO trajectory capture

        # -- TRL lifecycle -------------------------------------------------
        def reset(self, task_id: str | None = None, **_: Any) -> None:
            if self._runtime is not None:          # previous episode was not graded (e.g. crash)
                self._runtime.close_in_background()
            if task_id not in tasks:
                raise KeyError(f"unknown task_id {task_id!r} in training dataset")
            self._task = tasks[task_id]
            self._runtime = TaskRuntime(self._task, cfg, images, sandbox_factory)
            self._commands = []
            self._budget = ObservationBudget(cfg.agent)     # same observation shaping as evaluation
            self._start_error = None
            self._lock = None
            self._started_at = time.monotonic()
            self._timing = {"start_sec": 0.0, "tools_sec": 0.0, "verify_sec": 0.0}
            self.last_record = None
            return None                             # the prompt already holds the instruction

        async def _start(self, runtime: TaskRuntime) -> bool:
            if self._lock is None:
                self._lock = asyncio.Lock()
            async with self._lock:
                if runtime.sandbox is None and self._start_error is None:
                    began = time.monotonic()
                    try:
                        await runtime.astart()
                    except (SandboxError, OSError) as exc:
                        self._start_error = str(exc)[-1000:]
                    self._timing["start_sec"] += time.monotonic() - began
            return self._start_error is None

        async def _call_tool(self, tool: agent_tools.Tool, args: dict[str, Any]) -> str:
            runtime = self._runtime
            if runtime is None or self._task is None:
                return "error: no active episode"
            if tool.host_fn is not None:            # runs here, never in the task container
                began = time.monotonic()
                text, logged = await asyncio.to_thread(agent_tools.host_call, tool, args, self._task,
                                                       self._budget.render_limit)
                self._commands.append(logged)
                self._timing["tools_sec"] += time.monotonic() - began
                return self._budget.shape(text)
            try:
                assert tool.build is not None
                command, logged = tool.build(agent_tools.bind_arguments(tool, args))
            except agent_tools.ToolError as exc:
                return f"error: {exc}"
            if not await self._start(runtime):
                return f"error: the task environment failed to start: {self._start_error}"
            left = runtime.agent_time_left()
            if left is not None and left <= 0:
                return "error: the time limit for this task is exhausted; stop and summarise."
            self._commands.append(logged)
            began = time.monotonic()
            try:
                result = await runtime.arun_command(command)
            except (SandboxError, OSError) as exc:
                return f"error: sandbox failure: {exc}"
            finally:
                self._timing["tools_sec"] += time.monotonic() - began
            return self._budget.shape(tool.show(result, self._budget.render_limit))

        async def get_reward(self) -> float:
            task, runtime = self._task, self._runtime
            if task is None or runtime is None:
                return 0.0
            self._runtime = None
            verdict = None
            try:
                # The model may answer without calling a tool: grade an untouched environment.
                if await self._start(runtime):
                    began = time.monotonic()
                    verdict = await runtime.averify()
                    self._timing["verify_sec"] = time.monotonic() - began
            finally:
                try:
                    await runtime.aclose()
                except Exception:
                    runtime.close_in_background()
            if verdict is None:
                from ..env.runtime import VerifyResult
                verdict = VerifyResult(0.0, error=f"environment failed to start: {self._start_error}")
            flags = scan_commands(self._commands) + list(verdict.integrity)   # commands + filesystem evidence
            deltas = shaping_deltas(shaping, task, verdict, self._commands)
            record = score(verdict, flags, cfg.reward.penalize_hacking, deltas)
            self.last_record = {"task": task, "record": record, "flags": flags, "commands": list(self._commands),
                                "verdict": verdict}
            if on_result is not None:
                on_result(task, record)
            _log({"task_id": task.id, "reward": record.final, "verifier_reward": record.verifier,
                  "raw_reward": record.raw, "penalty": record.penalty, "penalized": record.penalized,
                  "reasons": record.reasons, "commands": self._commands, "turns": len(self._commands),
                  "flags": flags, "error": verdict.error, "stray_processes": verdict.stray_processes,
                  "timing": {k: round(v, 2) for k, v in self._timing.items()},
                  "duration_sec": round(time.monotonic() - self._started_at, 1), "time": time.time()})
            return record.final

    for tool in agent.tools:
        if tool.name in RESERVED or tool.name.startswith("_"):
            raise ValueError(f"tool name {tool.name!r} is reserved by the training environment")
        setattr(TerminalEnv, tool.name, _tool_method(tool))
    return TerminalEnv
