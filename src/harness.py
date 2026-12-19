"""THE ENGINE. Runs an agent against a task and produces (trajectory, reward).

Used by BOTH train.py (generate rollouts) and evaluate.py (benchmark).
This is what makes "any agent + any task" actually run together.
"""
from .reward import compute_reward
from .agent import Agent
from .task_loader import Task


def rollout(agent: Agent, task: Task) -> tuple[list, float]:
    """Run one episode and return (trajectory, reward).

    Single-turn (e.g. CUDA kernel):
      answer = agent.generate(task.instruction)[0]
      reward = compute_reward(task, answer)
      trajectory = [{"prompt": task.instruction, "answer": answer}]

    Agentic (multi-step):
      drive env.reset()/env.step() in a ReAct loop until done, collect the
      trajectory, then compute_reward on the final state.

    TODO (you): implement single-turn first; add the agentic branch later.
    """
    raise NotImplementedError


def rollout_group(agent: Agent, task: Task, n: int) -> list[tuple[list, float]]:
    """n rollouts of the same task (GRPO compares rewards within the group)."""
    # TODO (you): call agent.generate(task.instruction, n) and reward each
    raise NotImplementedError
