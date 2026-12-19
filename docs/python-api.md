# Python API

Everything the CLI does is available from Python. Import name: `forge_rl`.

## The high-level object

```python
from forge_rl import Forge

forge = Forge("my-agent", train={"max_steps": 100}, sandbox={"security": "strict"})

report = forge.validate()                 # ValidationReport
print(report.counts())                    # {"train": {"valid": 3, ...}, "test": {...}}
print(report.valid_ids("test"))

run = forge.run(name="exp-1")             # the whole pipeline; returns a Run
run = forge.resume("exp-1")               # continue an interrupted run
paths = forge.report("exp-1")             # {"html": Path, "md": Path, "json": Path}
print(forge.summary(run)["insights"])     # headline numbers and findings
```

Keyword arguments of `Forge(...)` override `forge.yaml` section by section (see
[configuration.md](configuration.md)).

## Building blocks

| module | what you get |
|---|---|
| `forge_rl.config` | `load_config(project_dir, overrides)`, `ForgeConfig` dataclasses |
| `forge_rl.tasks.loader` | `load_task(dir, split)`, `load_split(dir, split)` → `Task` |
| `forge_rl.tasks.validate` | `validate_tasks(cfg, splits=..., docker=True)` → `ValidationReport` |
| `forge_rl.env.runtime` | `TaskRuntime(task, cfg)`: `start()`, `run_command()`, `run_oracle()`, `verify()`, `close()` (+ async variants) |
| `forge_rl.agent.loop` | `run_episodes(jobs, policy, cfg)` → `list[Trajectory]` |
| `forge_rl.agent.policies` | `VLLMPolicy`, `HFPolicy`, `OpenAIPolicy`, `make_local_policy(cfg, model, adapter)` |
| `forge_rl.agent.tools` | the tool registry: `TOOLS`, `register(Tool(...))`, `tool_schemas(names)` |
| `forge_rl.reward` | `score(verify_result, flags, penalize_hacking)` → `RewardRecord` |
| `forge_rl.eval.evaluate` | `evaluate(cfg, tasks, policy, label=..., out_dir=...)` → summary dict |
| `forge_rl.eval.metrics` | `pass_at_k`, `summarize`, `compare` |
| `forge_rl.train.terminal_env` | `make_terminal_env(tasks, cfg)` → class for TRL's `environment_factory` |
| `forge_rl.train.grpo` | `train_grpo(cfg, tasks, model_path, output_dir)`, `batch_plan(...)` |
| `forge_rl.report.build` | `build_report(run_dir)`, `collect(run_dir)` |
| `forge_rl.report.compare` | `compare_runs([run_dir, ...])` |

## Evaluate any model on your tasks

```python
from pathlib import Path
from forge_rl.config import load_config
from forge_rl.tasks.loader import load_split
from forge_rl.agent.policies import OpenAIPolicy
from forge_rl.eval.evaluate import evaluate

cfg = load_config("my-agent")
tasks, _ = load_split(cfg.test_dir, "test")
policy = OpenAIPolicy("http://localhost:8000/v1", "my-model")     # e.g. `vllm serve` with tool calling
summary = evaluate(cfg, tasks, policy, label="my-model", out_dir=Path("evals"))
print(summary["pass@1"], summary["pass_at"]["pass@1"]["ci95"])
```

A policy is any object with `name` and `generate(conversations, tools) -> list[PolicyReply]`, so a custom
agent or a scripted baseline plugs in the same way.

## Agents, tools and reward shaping

See [agents.md](agents.md). In short:

```python
from forge_rl.agents import Agent, host_tool, load_agent, sandbox_tool

agent = load_agent(cfg)                       # whatever agent.type names
agent.build_messages(task)                    # the starting conversation
agent.tool_schemas()                          # what the model sees
run_episodes([(task, 0)], policy, cfg, agent=agent)
```

`forge_rl.agent.tools.register(tool)` adds a tool under a built-in name for the whole process; plugins
referenced from `forge.yaml` are usually simpler.

## Check a model

```python
from forge_rl.modelcheck import check_model
for check in check_model("Qwen/Qwen3-8B", agent.tool_schemas(), max_model_len=32768):
    print(check.status, check.name, check.detail)
```
