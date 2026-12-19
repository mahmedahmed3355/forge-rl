# forge-example-agent

A complete forge-rl plugin package. Copy it as the starting point for your own agent.

| Piece | File | Registered as |
|---|---|---|
| Agent (`CarefulAgent`): own instructions, task framing, tools, turn budget | `forge_example_agent/agent.py` | `careful` |
| Sandbox tool `search_code` (runs `grep` in the task container) | `forge_example_agent/tools.py` | `search_code` |
| Host tool `calculator` (runs in the forge process) | `forge_example_agent/tools.py` | `calculator` |
| Reward shaping `fewer_turns` | `forge_example_agent/rewards.py` | `fewer_turns` |

```bash
pip install -e examples/custom_agent
```

```yaml
# forge.yaml
agent:
  type: careful                 # or forge_example_agent.agent:CarefulAgent without installing
  # tools: left out -> CarefulAgent.default_tools
reward:
  shaping: [fewer_turns]
```

```bash
forge doctor                     # shows the agent and its tools
forge check-model Qwen/Qwen3-8B  # does this model's chat template work with these tools?
forge run
```

See `docs/agents.md` in the forge-rl repository for the full API.
