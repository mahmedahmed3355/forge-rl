"""Batched multi-turn agent loop used for evaluation, calibration and warm-up data.

All active episodes advance in lock-step: one batched generation call for every
episode's next turn, then all tool calls run in parallel containers. When an
episode ends it is graded in the background while the others continue.
Semantics match TRL's GRPO environment loop (same prompt, tool, observation
format and turn limit), so evaluation measures what training optimises.
"""
from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import ForgeConfig
from ..env.docker import ImageCache, SandboxError
from ..env.runtime import SandboxFactory, TaskRuntime, VerifyResult
from ..reward import load_shaping, score, shaping_deltas
from ..tasks.model import Task
from .context import ObservationBudget, estimate_tokens
from .hacking import scan_commands
from .policies import PolicyReply
from .tools import ToolError, host_call, prepare_call

DONE = "done"                    # the model stopped calling tools
MAX_TURNS = "max_turns"
AGENT_TIMEOUT = "agent_timeout"
CONTEXT = "context_exceeded"
POLICY_ERROR = "policy_error"
SANDBOX_ERROR = "sandbox_error"


@dataclass
class Trajectory:
    task_id: str
    split: str
    category: str
    attempt: int
    policy: str
    messages: list[dict[str, Any]]
    commands: list[str]
    turns: int
    termination: str
    reward: float                      # final reward (after the shared reward policy)
    success: bool
    verifier_reward: float = 0.0       # what the tests gave, clamped to [0, 1]
    penalty: float = 0.0
    reward_reasons: list[str] = field(default_factory=list)
    verify: dict[str, Any] = field(default_factory=dict)
    flags: list[dict[str, str]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_sec: float = 0.0
    error: str | None = None
    task_hash: str = ""
    compactions: int = 0               # times older tool output was elided to fit the context window

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trajectory:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def write_jsonl(path: Path, trajectories: list[Trajectory]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in trajectories:
            handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Trajectory]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [Trajectory.from_dict(json.loads(line)) for line in handle if line.strip()]


class _Episode:
    def __init__(self, task: Task, attempt: int, cfg: ForgeConfig, images: ImageCache,
                 factory: SandboxFactory | None, agent: Any, shaping: list[Any]):
        self.task = task
        self.attempt = attempt
        self.cfg = cfg
        self.agent = agent
        self.tools = agent.tools_by_name()
        self.shaping = shaping
        self.runtime = TaskRuntime(task, cfg, images, factory)
        self.messages = agent.build_messages(task)
        self.prompt_length = len(self.messages)
        self.budget = ObservationBudget(cfg.agent)
        self.compactions = 0
        self.commands: list[str] = []
        self.turns = 0
        self.termination: str | None = None
        self.error: str | None = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.started = time.monotonic()

    def finish(self, reason: str, error: str | None = None) -> None:
        if self.termination is None:
            self.termination = reason
            self.error = error

    def start(self) -> None:
        try:
            self.runtime.start()
        except (SandboxError, OSError) as exc:
            self.finish(SANDBOX_ERROR, str(exc)[-2000:])

    def execute(self, calls: list[dict[str, Any]]) -> None:
        if self.turns >= self.agent.max_turns:
            self.finish(MAX_TURNS)
            return
        self.turns += 1
        for call in calls:
            name = (call.get("function") or {}).get("name") if isinstance(call, dict) else None
            try:
                tool, args = prepare_call(call, self.tools)
                if tool.host_fn is not None:
                    content, logged = host_call(tool, args, self.task, self.budget.render_limit)
                    self.commands.append(logged)
                    self.messages.append({"role": "tool", "name": tool.name, "content": self.budget.shape(content)})
                    continue
                assert tool.build is not None
                command, logged = tool.build(args)
            except ToolError as exc:
                self.messages.append({"role": "tool", "name": name or "unknown",
                                      "content": json.dumps({"error": str(exc)})})
                continue
            left = self.runtime.agent_time_left()
            if left is not None and left <= 0:
                self.finish(AGENT_TIMEOUT)
                return
            self.commands.append(logged)
            try:
                result = self.runtime.run_command(command)
            except (SandboxError, OSError) as exc:
                self.finish(SANDBOX_ERROR, str(exc)[-2000:])
                return
            self.messages.append({"role": "tool", "name": tool.name,
                                  "content": self.budget.shape(tool.show(result, self.budget.render_limit))})

    def maybe_compact(self) -> None:
        """Before the next model call: shrink the history if it nears the context window."""
        ctx = self.cfg.agent.context
        if ctx.compaction == "none":
            return
        too_long = estimate_tokens(self.messages) >= ctx.compact_at * self.cfg.model.max_model_len
        if too_long and self.agent.compact(self.messages, self.prompt_length):
            self.compactions += 1

    def grade(self) -> VerifyResult:
        try:
            if self.runtime.sandbox is None:
                return VerifyResult(0.0, error=self.error or "sandbox never started")
            return self.runtime.verify()
        finally:
            self.runtime.close()

    def to_trajectory(self, verdict: VerifyResult, policy_name: str, threshold: float) -> Trajectory:
        flags = scan_commands(self.commands) + list(verdict.integrity)   # commands + filesystem evidence
        deltas = shaping_deltas(self.shaping, self.task, verdict, self.commands)
        record = score(verdict, flags, self.cfg.reward.penalize_hacking, deltas)
        return Trajectory(
            task_id=self.task.id, split=self.task.split, category=self.task.category, attempt=self.attempt,
            policy=policy_name, messages=self.messages, commands=self.commands, turns=self.turns,
            termination=self.termination or DONE, reward=record.final,
            success=record.verifier >= threshold - 1e-9 and not record.penalized, verifier_reward=record.verifier,
            penalty=record.penalty, reward_reasons=record.reasons, verify=verdict.to_dict(),
            flags=flags, prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens, duration_sec=round(time.monotonic() - self.started, 2),
            error=self.error, task_hash=self.task.content_hash, compactions=self.compactions)


def generate_safely(policy: Any, conversations: list[list[dict[str, Any]]], tools: list[dict[str, Any]],
                    retries: int = 2, backoff: float = 2.0) -> list[PolicyReply]:
    """One reply per conversation, always. A backend that crashes is retried; one that returns the wrong
    number of replies or keeps failing turns into per-episode policy errors instead of a lost batch."""
    error = "unknown policy failure"
    for attempt in range(retries + 1):
        try:
            replies = list(policy.generate(conversations, tools))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:2000]
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
            continue
        if len(replies) != len(conversations):
            error = f"policy returned {len(replies)} replies for {len(conversations)} conversations"
            break
        return [r if r is not None else PolicyReply({"role": "assistant", "content": ""}, error="policy returned no reply")
                for r in replies]
    return [PolicyReply({"role": "assistant", "content": ""}, error=error) for _ in conversations]


def run_episodes(jobs: list[tuple[Task, int]], policy: Any, cfg: ForgeConfig, *,
                 images: ImageCache | None = None, sandbox_factory: SandboxFactory | None = None,
                 on_done: Callable[[Trajectory], None] | None = None, agent: Any = None,
                 on_message: Callable[[Task, int, dict[str, Any]], None] | None = None) -> list[Trajectory]:
    """Run (task, attempt) jobs to completion and return their graded trajectories.

    on_message(task, attempt, message) sees every message as the conversation grows (`forge try`)."""
    from ..agents import load_agent
    images = images or ImageCache(cfg.sandbox.docker_bin)
    agent = agent or load_agent(cfg)
    shaping = load_shaping(cfg.reward.shaping)
    tools = agent.tool_schemas()
    limit = max(1, cfg.sandbox.max_concurrency)
    threshold = cfg.eval.success_threshold
    queue = deque(jobs)
    active: list[_Episode] = []
    grading: list[tuple[_Episode, Future]] = []
    results: list[Trajectory] = []
    created: list[_Episode] = []

    pool = ThreadPoolExecutor(max_workers=limit)
    graders = ThreadPoolExecutor(max_workers=limit)
    try:
        emitted: dict[int, int] = {}

        def emit(episodes: list[_Episode]) -> None:
            if on_message is None:
                return
            for episode in episodes:
                start = emitted.get(id(episode), 0)
                for message in episode.messages[start:]:
                    on_message(episode.task, episode.attempt, message)
                emitted[id(episode)] = len(episode.messages)

        def retire(episode: _Episode) -> None:
            grading.append((episode, graders.submit(episode.grade)))

        def collect(block: bool) -> None:
            still = []
            for episode, future in grading:
                if block or future.done():
                    trajectory = episode.to_trajectory(future.result(), policy.name, threshold)
                    results.append(trajectory)
                    if on_done:
                        on_done(trajectory)
                else:
                    still.append((episode, future))
            grading[:] = still

        while queue or active:
            fresh: list[_Episode] = []
            while queue and len(active) + len(fresh) < limit:
                task, attempt = queue.popleft()
                fresh.append(_Episode(task, attempt, cfg, images, sandbox_factory, agent, shaping))
                created.append(fresh[-1])
            list(pool.map(lambda e: e.start(), fresh))
            emit(fresh)
            for episode in fresh:
                (retire if episode.termination else active.append)(episode)
            if not active:
                collect(block=False)
                continue

            for episode in active:
                episode.maybe_compact()
            replies = generate_safely(policy, [e.messages for e in active], tools)
            runnable: list[tuple[_Episode, list]] = []
            for episode, reply in zip(active, replies, strict=False):
                episode.prompt_tokens += reply.prompt_tokens
                episode.completion_tokens += reply.completion_tokens
                if reply.error:
                    episode.finish(CONTEXT if reply.error == "context_exceeded" else POLICY_ERROR,
                                   None if reply.error == "context_exceeded" else reply.error)
                    continue
                episode.messages.append(reply.message)
                calls = reply.message.get("tool_calls") or []
                if calls:
                    runnable.append((episode, calls))
                else:
                    episode.finish(DONE)
            list(pool.map(lambda item: item[0].execute(item[1]), runnable))
            emit(active)

            remaining = []
            for episode in active:
                if episode.termination is None:
                    left = episode.runtime.agent_time_left()
                    if left is not None and left <= 0:
                        episode.finish(AGENT_TIMEOUT)
                if episode.termination:
                    retire(episode)
                else:
                    remaining.append(episode)
            active = remaining
            collect(block=False)
        collect(block=True)
    finally:
        # Interrupted (Ctrl-C, SIGTERM, a crash): no container may outlive the loop.
        for _, future in grading:
            future.cancel()
        graders.shutdown(wait=True)         # running gradings close their own containers
        for episode in created:
            episode.runtime.close_in_background()
        pool.shutdown(wait=True)
    order = {(task.id, attempt): i for i, (task, attempt) in enumerate(jobs)}
    results.sort(key=lambda t: order.get((t.task_id, t.attempt), 0))
    return results
