"""Gymnasium-style environment for AGENTIC (multi-step) tasks.

Single-turn tasks (e.g. "write this CUDA kernel") do not need this file —
the harness just calls agent.generate once and verifies.

Use this when the agent must interact step-by-step (run a command, read output,
act again) inside a persistent environment (a shell / container).
"""
import gymnasium as gym


class TaskEnv(gym.Env):
    def __init__(self, task):
        self.task = task
        # TODO (you): set up the environment (e.g. a container / working dir)

    def reset(self):
        """Return the initial observation (usually the task instruction)."""
        raise NotImplementedError

    def step(self, action):
        """Execute the agent's action; return (observation, done)."""
        raise NotImplementedError
