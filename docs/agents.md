# Bring your own agent

forge-rl trains a **model inside an agent**. The agent is everything except the weights: the
instructions, how a task is presented, which tools exist and how many turns are allowed. The same
agent object is used for evaluation, warm-up data, GRPO training and the trajectory store, so the
model is always trained in exactly the scaffold it will be evaluated (and later deployed) in.

```
forge.yaml ──► Agent ──► build_messages(task) ─┬─► evaluation loop (vLLM / HF / API)
                │                               └─► GRPO dataset prompts (TRL)
                ├─► tools ───────────────────────┬─► evaluation loop
                │                                 └─► TerminalEnv methods (TRL environment_factory)
                └─► max_turns
reward.shaping ──► reward.score()  (shared by evaluation and training)
model.tool_parser ──► how tool calls are read from text (when TRL does not know the template)
```

## 1. Write an agent

```python
# plugins.py, next to forge.yaml (or any installed package)
from forge_rl.agents import Agent


class CoderAgent(Agent):
    name = "coder"
    default_tools = ["run_command", "read_file", "write_file"]

    def system_prompt(self, task):
        return "You are a careful senior engineer. Read before you edit. Run the code to check your work."

    def user_prompt(self, task):
        return f"[{task.category}] {task.instruction}"

    @property
    def max_turns(self):
        return 40
```

```yaml
# forge.yaml
agent:
  type: plugins:CoderAgent
```

Hooks you can override:

| Hook | Default | Used for |
|---|---|---|
| `system_prompt(task)` | `agent.system_prompt` or the built-in prompt | first message |
| `user_prompt(task)` | the task's `instruction.md` | second message |
| `build_messages(task)` | `[system, user]` | the whole starting conversation (e.g. few-shot examples, or no system message for templates that reject one) |
| `default_tools` | `["run_command"]` | tools when `agent.tools` is not set |
| `max_turns` | `agent.max_turns` | turn budget in evaluation **and** `max_tool_calling_iterations` in GRPO |

`task` is a `forge_rl.tasks.model.Task` (`id`, `instruction`, `category`, `difficulty`, `metadata`, ...).
Never put anything from `tests/` or `solution/` into the prompt.

## 2. Add tools

Two kinds, both described to the model by the function's **signature and Google-style docstring**
(parameter types: `str`, `int`, `float`, `bool`, `list`, `dict`).

**Sandbox tools** run inside the task container as the agent user, with the same limits, timeouts and
reward-hacking checks as `run_command`. The function returns the shell command:

```python
import shlex
from forge_rl.agents import ToolError, sandbox_tool


@sandbox_tool
def search_code(pattern: str, path: str = ".") -> str:
    """Search files for a regular expression and return matching lines.

    Args:
        pattern: Extended regular expression to look for.
        path: Directory or file to search.
    """
    if not pattern:
        raise ToolError("pattern must not be empty")     # shown to the model, nothing runs
    return f"grep -rnE -- {shlex.quote(pattern)} {shlex.quote(path)} | head -n 200"
```

Always `shlex.quote` arguments that go into the command.

**Host tools** run in the forge process and never touch the container: documentation lookup,
a calculator, an internal API. They must be thread-safe (rollouts run concurrently) and must never
expose the task's tests or solution:

```python
from forge_rl.agents import host_tool


@host_tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression.

    Args:
        expression: For example `(17 + 5) * 3`.
    """
    ...
```

Use them from the agent (`default_tools = ["run_command", search_code, calculator]`) or from the config:

```yaml
agent:
  tools: [run_command, read_file, plugins:search_code, plugins:calculator]
```

Arguments are checked against the signature before anything runs; a wrong or missing argument is
returned to the model as an error message. The schema the model sees in evaluation is exactly the
schema TRL builds for training (tested).

### Task MCP servers

Harbor tasks can ship an MCP server inside their environment (`[[environment.mcp_servers]]`). Give the agent
the two built-in tools that reach it:

```yaml
agent:
  tools: [run_command, read_file, write_file, mcp_list_tools, mcp_call_tool]
```

`mcp_list_tools()` shows every server's tools and argument schemas; `mcp_call_tool(server, tool, arguments)`
calls one. Both run forge's small MCP client inside the task container (the servers listen there, usually
with no network), over streamable HTTP or stdio; the image needs `python3`. `forge validate` warns when a
task has MCP servers and the agent lacks these tools.

## 3. Reward shaping (optional)

The verifier's reward stays the main signal. A shaping function adds a small delta:

```python
def fewer_turns(task, verdict, commands):
    """-0.01 per tool call beyond 5 on solved tasks, at most -0.1. None = no opinion."""
    if verdict.reward < 1.0:
        return None
    return -min(0.1, 0.01 * max(0, len(commands) - 5))
```

```yaml
reward:
  shaping: [plugins:fewer_turns]
```

Order: verifier reward → + deltas → clamp to [0, 1] → reward-hacking penalty (still 0 for tampering).
A shaping function that raises is reported in `reward_reasons` and contributes 0. `success` (and
pass@k) always comes from the verifier, never from shaping.

Keep deltas small: a model optimises whatever you reward, including the bonus instead of the task.

## 4. Package and share it

Install a package that declares entry points and users refer to everything by name:

```toml
[project.entry-points."forge_rl.agents"]
careful = "my_agents.agent:CarefulAgent"

[project.entry-points."forge_rl.tools"]
search_code = "my_agents.tools:search_code"

[project.entry-points."forge_rl.rewards"]
fewer_turns = "my_agents.rewards:fewer_turns"
```

```yaml
agent: {type: careful, tools: [run_command, search_code]}
reward: {shaping: [fewer_turns]}
```

A complete example is in [`examples/custom_agent`](../examples/custom_agent).

## 5. Check your model before renting a GPU

```bash
forge check-model Qwen/Qwen3-8B
forge check-model Qwen/Qwen3-Coder-30B-A3B-Instruct -s model.tool_parser=qwen3_coder
```

Downloads only the tokenizer and config, then checks with **your agent's tools**:

| Check | Why it matters |
|---|---|
| chat template / tools in prompt | a template that ignores `tools` means the model never sees them |
| system message | some templates reject a system role; override `build_messages` |
| TRL tool-call parsing | GRPO will not start if TRL does not know the template |
| round trip | a tool call in the model's own format is parsed back exactly; tells you the format |
| multi-turn prefix | TRL needs it (or a training template it ships) for multi-turn rollouts |
| SFT assistant-only loss | otherwise warm-up also trains on prompts and tool output |
| context window | vs `model.max_model_len` |

`model.tool_parser` (`auto`, `hermes`, `qwen3_coder`, `mistral`, `json`) is used when TRL cannot
parse the template itself (evaluation, SFT data, API teachers that return calls as text).
`warmup.teacher.tool_parser` does the same for the teacher endpoint.

## What is not supported yet

**Black-box agents** (an existing CLI agent with its own loop that only talks to an
OpenAI-compatible URL) cannot be trained token-exactly through this API: forge-rl has to own the loop
to record token ids and masks. Planned: a recording proxy in front of `vllm serve` that captures
tokens per episode (see the roadmap). Until then, port the agent's prompt and tools into an `Agent`
subclass; for most agents that is the whole agent.
