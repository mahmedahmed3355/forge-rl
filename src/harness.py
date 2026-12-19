"""Rollout orchestration shared by training and evaluation."""
from __future__ import annotations

from .agent import Agent
from .reward import RewardResult, compute_reward
from .task_loader import Task


def build_prompt(task: Task) -> str:
    return (
        f"You are solving an engineering task. Follow the instruction exactly.\n\n"
        f"Task ID: {task.id}\nDomain: {task.domain}\nDifficulty: {task.difficulty}\n\n"
        f"{task.instruction}\n\n"
        f"Return only the requested artifact. Do not include explanations unless requested."
    )


def rollout(agent: Agent, task: Task) -> tuple[list[dict], float]:
    answer = agent.generate(build_prompt(task), n=1)[0]
    result: RewardResult = compute_reward(task, answer)
    trajectory = [{
        "task_id": task.id,
        "prompt": build_prompt(task),
        "completion": answer,
        "reward": result.reward,
        "passed": result.passed,
        "verifier_stdout": result.stdout,
        "verifier_stderr": result.stderr,
    }]
    return trajectory, result.reward


def rollout_group(agent: Agent, task: Task, n: int) -> list[tuple[list[dict], float]]:
    if n < 1:
        raise ValueError("n must be at least 1")
    completions = agent.generate(build_prompt(task), n=n)
    if len(completions) != n:
        raise RuntimeError(f"Agent returned {len(completions)} completions; expected {n}")
    results = []
    for answer in completions:
        result = compute_reward(task, answer)
        trajectory = [{
            "task_id": task.id, "prompt": build_prompt(task),
            "completion": answer, "reward": result.reward,
            "passed": result.passed, "verifier_stdout": result.stdout,
            "verifier_stderr": result.stderr,
        }]
        results.append((trajectory, result.reward))
    return results
