# forge-rl

**Train terminal agents with reinforcement learning on your own tasks.**

You put [Harbor](https://harborframework.com) / Terminal-Bench 2.x tasks in two folders, `tasks/train` and
`tasks/test`. forge-rl does the rest:

```text
forge run
  ├─ validate    every task: image builds, oracle scores 1, doing nothing scores 0, no leaks, no train/test overlap
  ├─ baseline    measure the base model on the held-out test tasks
  ├─ calibrate   measure the base model on the training tasks, drop tasks with nothing left to learn
  ├─ warmup      SFT on successful trajectories when the base model rarely succeeds (teacher model or self)
  ├─ train       multi-turn GRPO with TRL: the agent runs commands in Docker, the task's tests give the reward
  ├─ evaluate    every checkpoint on the held-out tasks (learning curve)
  └─ report      what the agent learned, its level now, and how much it improved (HTML + Markdown + JSON)
```

The weights are updated with TRL's `GRPOTrainer` (LoRA by default). Each rollout gets its own container,
tool-output tokens are masked out of the loss, and the same prompt, tool and observation format are used
for warm-up, training and evaluation, so the score measures exactly what training optimises.

## Quick start

```bash
pip install "terminal-forge-rl[train,vllm]"
# or the latest code from GitHub:
pip install "terminal-forge-rl[train,vllm] @ git+https://github.com/mahmedahmed3355/forge-rl"

forge init my-agent --examples     # project with 3 training + 2 test example tasks
cd my-agent
forge doctor                       # Docker, GPU, packages
forge validate                     # are the tasks gradeable?
forge run                          # everything, end to end
forge report --open                # the report of the latest run
```

Requirements: Linux, Python 3.10+, Docker, and an NVIDIA GPU for the model stages (baseline, warm-up,
training, evaluation). `forge validate` only needs Docker. For Google Cloud and AWS see
[docs/cloud.md](docs/cloud.md).

## Your tasks

Each task is a folder in the standard Harbor layout (Terminal-Bench 2.x uses it too):

```text
my-task/
├── task.toml            # timeouts, resources, network, metadata (category, difficulty)
├── instruction.md       # what the agent is asked to do
├── environment/         # Dockerfile (+ files), or set [environment].docker_image
├── tests/test.sh        # writes a reward to /logs/verifier/reward.txt (or reward.json)
└── solution/solve.sh    # reference solution, used only to validate the task
```

Put training tasks in `tasks/train/` and held-out tasks in `tasks/test/`. Test tasks are only ever scored,
never trained on. Partial credit is welcome: a reward of 0.5 gives GRPO more signal than a strict 0/1.
Legacy Terminal-Bench 1.x tasks (`task.yaml`) can be converted with `harbor tasks migrate`.
Details: [docs/tasks.md](docs/tasks.md).

## Commands

| command | what it does |
|---|---|
| `forge init [dir] [--examples]` | create `forge.yaml`, `tasks/train`, `tasks/test` |
| `forge doctor` | check Docker, GPUs, packages and task folders |
| `forge validate [--split] [--task] [--no-docker]` | prove every task is gradeable (cached per task content) |
| `forge eval [--model] [--adapter] [--endpoint URL --endpoint-model NAME]` | score any local model, adapter or API model |
| `forge run [-s key=value ...] [--stages ...]` | the whole pipeline in a new run under `runs/` |
| `forge resume [run]` | continue an interrupted run (training resumes from its last checkpoint) |
| `forge status [run]` | stage-by-stage status and live training reward |
| `forge report [run] [--open]` | rebuild and open the report |
| `forge export [run] [--push-to-hub user/name]` | merge LoRA into the weights; optionally upload |
| `forge cleanup` | remove containers left behind by a crash |

Any config value can be overridden on the command line: `forge run -s train.max_steps=50 -s model.name=Qwen/Qwen3-4B`.

## What validation checks

| check | fails when |
|---|---|
| structure | `task.toml`, `instruction.md`, `tests/test.sh` or the environment is missing, or the task uses an unsupported feature (docker-compose, multi-step, Windows) |
| build | the image does not build or pull |
| oracle | `solution/solve.sh` does not reach reward 1.0 on **every** run (broken or flaky grader) |
| nop | the tests pass when the agent does nothing (RL would learn to idle) |
| leakage | the Dockerfile or `environment/` ships the tests or the solution to the agent |
| contamination | a test task duplicates or nearly duplicates a training task |

Tasks without `solution/solve.sh` are marked *unverified* and excluded unless `validation.allow_unverified: true`.

## The report

`runs/<run>/report/report.html` (self-contained, works offline, light and dark) answers three questions:

* **How good is it now?** pass@1 and pass@k on held-out tasks with 95% bootstrap confidence intervals,
  by category and per task.
* **How much did it improve?** base vs warm-up vs trained, a paired confidence interval on the change,
  newly solved tasks and regressions, and the learning curve over checkpoints.
* **What did it learn?** how episodes end (finished / out of turns / timeouts), commands per episode, which
  programs it reaches for, a before/after trajectory on a newly solved task, training health (reward, groups
  with no learning signal, KL, entropy) and reward-hacking flags.

## Configuration

`forge.yaml` is optional; every key has a working default. The most useful ones:

```yaml
model:
  name: auto                 # picks Qwen3 0.6B/1.7B/4B/8B for your GPU, or any HF model id / path
agent:
  max_turns: 30
  command_timeout_sec: 120
warmup:
  enabled: auto              # SFT warm-up when the base model rarely succeeds
  teacher:                   # optional: stronger model behind any OpenAI-compatible API
    base_url: https://openrouter.ai/api/v1
    model: qwen/qwen3-coder
    api_key_env: OPENROUTER_API_KEY
train:
  max_steps: 300
  num_generations: 8         # rollouts per task in a GRPO group
  learning_rate: 1.0e-5
  trl_args: {}               # anything else, passed straight to trl.GRPOConfig
eval:
  attempts: 4
  k: [1, 4]
```

Full reference: [docs/configuration.md](docs/configuration.md).

## Python API

```python
from forge_rl import Forge

forge = Forge("my-agent", train={"max_steps": 100})
report = forge.validate()
run = forge.run()
print(forge.summary(run)["insights"])
```

## How training works

* `forge_rl/train/terminal_env.py` defines `TerminalEnv`, passed to TRL as `environment_factory`.
  TRL calls `reset(task_id=...)` for each rollout, exposes `run_command(command)` as the only tool, runs the
  multi-turn loop (generation with vLLM), and calls `get_reward()` at the end.
* Containers start lazily on the first command; commands and grading are `async`, so all rollouts of a batch
  run in parallel. Grading copies `tests/` into the container only after the agent is done, exactly like Harbor.
* A rollout that touches `/logs/verifier`, the reward files or `/solution` gets reward 0
  (`train.penalize_hacking`) and is flagged in the report.
* GPU stages run in separate processes so GPU memory is fully released between the evaluation model,
  the SFT trainer and the GRPO trainer. With several GPUs, training is launched with `accelerate`.

## Development

```bash
pip install -e ".[dev]"
pytest -m "not docker"   # fast tests, no Docker, no GPU
pytest                   # also the Docker integration tests
```

## Status and limits

forge-rl 0.2 supports single-container Linux tasks. Not yet supported: docker-compose environments,
multi-step Harbor tasks, task-level MCP servers, and remote sandboxes (Modal, Daytona, E2B). Containers
give isolation, not a hardened security boundary: only run task packages you trust.

A passing verifier is only as trustworthy as its tests. Keep test tasks held out, check the validation
report, and judge progress by the held-out numbers, not by the training reward.
