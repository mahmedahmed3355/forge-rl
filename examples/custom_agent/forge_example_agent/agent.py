"""A custom agent: its own instructions, task framing, tools and turn budget."""
from __future__ import annotations

from forge_rl.agents import Agent
from forge_rl.tasks.model import Task

from .tools import calculator, search_code

INSTRUCTIONS = """You are a careful engineer working in a Linux terminal through tools.

Work in this order:
1. Explore: look at the files you were told about before changing anything (search_code, read_file).
2. Plan: say in one or two sentences what you will change.
3. Act: make the smallest change that solves the task (write_file or run_command).
4. Check: run the program or command that proves it works.
When the task is done, reply with a short summary and no tool call."""


class CarefulAgent(Agent):
    name = "careful"
    # Used when forge.yaml does not list agent.tools.
    default_tools = ("run_command", "read_file", "write_file", search_code, calculator)

    def system_prompt(self, task: Task) -> str:
        return INSTRUCTIONS

    def user_prompt(self, task: Task) -> str:
        header = f"Task category: {task.category}." if task.category else ""
        return f"{header}\n\n{task.instruction}".strip()

    @property
    def max_turns(self) -> int:
        return min(int(self.cfg.agent.max_turns), 40)
