"""The Agent API: everything that defines how the model works on a task, except its weights.

An agent decides the system prompt, how the task is presented, which tools exist, and the turn
budget. The same agent object drives evaluation, warm-up data collection and GRPO training, so a
model is always trained with exactly the scaffold it is evaluated in.

Write your own by subclassing `Agent` and pointing `agent.type` at it::

    # my_agents/coder.py
    from forge_rl.agents import Agent

    class CoderAgent(Agent):
        name = "coder"
        default_tools = ["run_command", "read_file", "write_file", "my_agents.tools:run_tests"]

        def system_prompt(self, task):
            return "You are a careful senior engineer. Read the code before changing it. ..."

        def user_prompt(self, task):
            return f"Repository task ({task.category}):\\n\\n{task.instruction}"

    # forge.yaml
    agent:
      type: my_agents.coder:CoderAgent

Agents whose loop you do not control (an existing CLI agent talking to an OpenAI-compatible
endpoint) are "black-box" agents and need the recording proxy (see docs/agents.md, roadmap).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .agent.tools import SYSTEM_PROMPT, Tool, ToolError, get_tools, host_tool, sandbox_tool, schema_for
from .tasks.model import Task


class Agent:
    """The built-in terminal agent. Subclass it and override any of the hooks below."""

    name = "terminal"
    #: Tools used when the config does not list any (agent.tools): Tool objects, built-in names
    #: or plugins ("module:attribute" / entry-point names).
    default_tools: Sequence[Any] = ("run_command",)

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self._tool_specs = list(cfg.agent.tools) if cfg.agent.tools else list(type(self).default_tools)
        self._tools = get_tools(self._tool_specs)

    # ---------------------------------------------------------------- hooks
    def system_prompt(self, task: Task) -> str:
        return self.cfg.agent.system_prompt or SYSTEM_PROMPT

    def user_prompt(self, task: Task) -> str:
        return task.instruction

    def build_messages(self, task: Task) -> list[dict[str, Any]]:
        """The conversation the model starts from (training and evaluation alike)."""
        return [{"role": "system", "content": self.system_prompt(task)},
                {"role": "user", "content": self.user_prompt(task)}]

    @property
    def max_turns(self) -> int:
        return int(self.cfg.agent.max_turns)

    def compact(self, messages: list[dict[str, Any]], prompt_length: int) -> int:
        """Shrink the conversation when it nears the context window (forge's own loop only; see
        forge_rl/agent/context.py). Edit `messages` in place, return how many messages changed. The default
        follows agent.context.compaction; override it for your own strategy, e.g. a summary."""
        ctx = self.cfg.agent.context
        if ctx.compaction == "elide":
            from .agent.context import elide_history
            return elide_history(messages, prompt_length, ctx.keep_recent_turns)
        return 0

    # --------------------------------------------------------------- tools
    @property
    def tools(self) -> list[Tool]:
        return list(self._tools)

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self._tools]

    def tools_by_name(self) -> dict[str, Tool]:
        return {tool.name: tool for tool in self._tools}

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [schema_for(tool) for tool in self._tools]

    def describe(self) -> dict[str, Any]:
        return {"agent": f"{type(self).__module__}:{type(self).__qualname__}", "name": self.name,
                "tools": self.tool_names, "max_turns": self.max_turns}


TerminalAgent = Agent
__all__ = ["BUILTIN_AGENTS", "Agent", "TerminalAgent", "Tool", "ToolError", "host_tool", "load_agent", "sandbox_tool"]
BUILTIN_AGENTS: dict[str, type[Agent]] = {"terminal": TerminalAgent}


def load_agent(cfg: Any) -> Agent:
    """Instantiate the agent named by `agent.type` (built-in name, 'module:Class' or entry point)."""
    spec = cfg.agent.type
    if spec in BUILTIN_AGENTS:
        return BUILTIN_AGENTS[spec](cfg)
    from .plugins import add_project_path, load_object
    add_project_path(cfg.project_dir)      # also done by load_config; kept for hand-built configs
    obj = load_object(spec, "forge_rl.agents")
    agent = obj(cfg) if callable(obj) else obj
    if not isinstance(agent, Agent):
        raise TypeError(f"agent {spec!r} must be a subclass of forge_rl.agents.Agent (got {type(agent).__name__})")
    return agent
