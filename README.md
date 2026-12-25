# forge-rl

**A Harbor-compatible environment, task-audit and RL workbench for terminal agents. Training runs on
Hugging Face TRL.**

You have terminal tasks ([Harbor](https://harborframework.com) / Terminal-Bench 2.x format) and a model or an
agent. forge-rl tells you whether your tasks can be trusted as a reward, runs your agent on them in isolated
containers, trains it with TRL (SFT, DPO, multi-turn GRPO) and shows you what changed, with evidence.

| layer | what forge-rl does | commands |
|---|---|---|
| **Trust the tasks** | prove each task is gradeable, try to pass it *without* solving it, run its known wrong solutions (mutants), detect tampering with the grader | `forge validate`, `forge audit`, integrity checks |
| **Run the agent** | your agent (prompt, tools, MCP, context policy) in a container per episode, the same harness for evaluation and training; or any outside agent over MCP, graded the same way | `forge try`, `forge eval`, `forge serve-mcp`, Agent API |
| **Learn and measure** | TRL SFT / DPO / GRPO with curriculum and balanced sampling, more training tasks generated from each one (variants, bug-fix tasks), every attempt stored, reports with confidence intervals and failure analysis | `forge run`, `forge experiment`, `forge learn`, `forge failures` |

**What it is not:** a distributed RL engine. Training throughput across many GPUs and nodes is what TRL,
veRL, OpenRLHF and SkyRL are built for; forge-rl uses TRL for the optimisation and focuses on the parts those
leave to you: tasks and rewards you can trust, the agent harness, and evidence of what training did. See the
[case study](docs/case-study.md) for real outputs.

`forge run` puts the pieces together, from two folders of tasks, `tasks/train` and `tasks/test`:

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
tool-output tokens are masked out of the loss, and the same prompt, tools, observation format and **reward
policy** are used for warm-up, training and evaluation, so the score measures exactly what training optimises.

```mermaid
flowchart LR
    A[tasks/train + tasks/test] --> V[validate] --> B[baseline] --> C[calibrate] --> W[warm-up SFT]
    W --> G[GRPO with TRL] --> E[evaluate checkpoints] --> R[report]
    G <--> D[(Docker container per rollout)]
```

More detail: [docs/architecture.md](docs/architecture.md).

## Quick start

```bash
pip install "terminal-forge-rl[train,vllm] @ git+https://github.com/mahmedahmed3355/forge-rl"
# not on PyPI yet; once it is: pip install "terminal-forge-rl[train,vllm]"

forge init my-agent --examples     # project with 3 training + 2 test example tasks
cd my-agent
forge doctor                       # Docker, GPU, packages
forge validate                     # are the tasks gradeable?
forge run                          # everything, end to end
forge report --open                # the report of the latest run
```

Requirements: Linux, Python 3.10+, Docker, and an NVIDIA GPU for the model stages (baseline, warm-up,
training, evaluation). `forge validate` only needs Docker. GPU options: Google Cloud / AWS
([docs/cloud.md](docs/cloud.md), with a one-command VM script for Google Cloud), or any GPU machine that can
reach a Docker host (`sandbox.docker_host`).

## What you bring, what you get

An agent here is **a model** (the weights that learn) **inside a scaffold** (instructions, tools, turn
budget). You bring:

| You bring | How | Required? |
|---|---|---|
| **Tasks** in Harbor format, split into `tasks/train` and `tasks/test` | folders | yes, and the only thing nobody can make for you |
| **A model with open weights**: a Hugging Face id (`Qwen/Qwen3-4B`) or a local folder with full weights (e.g. your own fine-tune) | `model.name` | no: `auto` picks a Qwen3 size for your GPU |
| **A LoRA adapter** you already trained, to continue from it | `model.adapter` (folder or HF repo id) | no |
| **Your scaffold**: your agent's prompt, tools and turn budget | `agent.type: module:Class` ([docs/agents.md](docs/agents.md)) | no: the built-in terminal agent is used |
| **A teacher model** behind any OpenAI-compatible API, for warm-up demonstrations | `warmup.teacher` | no |

And you get:

* a **LoRA adapter** trained on your tasks (LoRA is the default; `train.lora.enabled: false` trains all
  weights if your GPU can hold them), and with `forge export` the **merged model**, optionally pushed to
  Hugging Face;
* the **report**: before/after on held-out tasks, learning curve, what it learned, reward-hacking checks;
* every attempt in the **trajectory store**, exportable for SFT / DPO.

Notes:

* With `model.adapter`, the adapter is merged into the base weights once per run; the baseline measures
  *your* model (base + adapter), and training continues from there. With `model.name: auto` the base model
  is read from the adapter's `adapter_config.json`.
* **API-only models** (GPT, Claude, Gemini) have no weights to train. They can be a warm-up teacher
  (mind the provider's terms on training other models with their outputs) or be measured with
  `forge eval --endpoint`.
* Check a model before renting a GPU: `forge check-model <model>` (chat template, tools, tool-call parsing).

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

Start a task with `forge tasks new my-task`, or import a whole suite:
`forge tasks pull https://github.com/org/tasks --path tasks --test-fraction 0.2` (reproducible split stratified
by category; the same task id never lands in both splits). Details: [docs/tasks.md](docs/tasks.md).

## Commands

| command | what it does |
|---|---|
| `forge init [dir] [--examples]` | create `forge.yaml`, `tasks/train`, `tasks/test` |
| `forge doctor` | check Docker, GPUs, packages, task folders and your agent / plugins |
| `forge check-model [model]` | does this model's chat template work with your agent's tools, TRL and the parsers? (tokenizer only, no GPU) |
| `forge tasks new NAME` | a new task folder with every file in place and TODOs to fill in |
| `forge tasks pull SOURCE [--test-fraction 0.2]` | import Harbor tasks from a folder or git repo, stable stratified train/test split, provenance in `tasks/SOURCES.json` |
| `forge tasks variants` | training variants that start at a later milestone, from `solution/steps/` |
| `forge tasks bugfixes [--no-hint]` | one debugging task per mutant of a training task: the finished project with that mistake put back in ([docs/mutants.md](docs/mutants.md#bug-fix-tasks)) |
| `forge tasks stats` | tasks per split, category, difficulty, validation status, variants, bug-fix tasks and mutants |
| `forge validate [--split] [--task] [--no-docker] [--harbor/--harbor-run]` | prove every task is gradeable (cached per task content); optionally that Harbor reads, lints and runs it the same way |
| `forge audit [--split] [--task]` | try to pass each task's tests **without** solving it (empty outputs, junk, wiped workdir, planted reward, the task's mutants); weak tests teach shortcuts |
| `forge try TASK [--model/--run/--endpoint]` | watch the agent work on one task turn by turn, then how it was graded |
| `forge eval [--model] [--adapter] [--endpoint URL --endpoint-model NAME]` | score any local model, adapter or API model |
| `forge run [-s key=value ...] [--stages ...]` | the whole pipeline in a new run under `runs/` |
| `forge experiment plan / check / run / status FILE` | a whole study (arms x seeds) from one file: preflight, runs that continue where they stopped, one summary ([docs/experiments.md](docs/experiments.md)) |
| `forge resume [run]` | continue an interrupted run (training resumes from its last checkpoint) |
| `forge status [run]` | stage-by-stage status and live training reward |
| `forge report [run] [--open]` | rebuild and open the report |
| `forge compare run1 run2 ...` | seed studies (mean ± spread) and ablations (which config keys differ) |
| `forge failures [run] [--label final]` | why attempts failed: looping, out of turns, tool errors, context overflow, near miss... |
| `forge traj stats / ls / show / export` | the trajectory store: every attempt ever made, exportable for RFT / DPO |
| `forge collect --teacher / --model` | attempt the training tasks with a teacher (any OpenAI-compatible API) or a local model; keep every attempt |
| `forge import FILE --against DIR...` | other agents' trajectories (terminus-2 format) as warm-up rows, minus any that overlap your benchmarks ([docs/import.md](docs/import.md)) |
| `forge learn sft / dpo` | train an adapter from the store: imitate successes (distillation) or prefer them over failures |
| `forge export [run] [--push-to-hub user/name]` | merge LoRA into the weights; optionally upload |
| `forge serve [run]` | serve the trained agent with vLLM (right tool-call parser) and write its prompt + tools to `agent.json` |
| `forge serve-mcp` | offer the tasks over MCP: any agent (Claude Code, Cursor...) works in forge's sandbox and forge grades it ([docs/mcp-server.md](docs/mcp-server.md)) |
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

## Reward integrity and sandboxing

The reward is the whole training signal, so forge-rl protects it at every step:

* **Security profile** (`sandbox.security`): `standard` drops Linux capabilities the agent does not need and
  sets `no-new-privileges`; `strict` also runs the agent as an unprivileged user that cannot modify system
  files or the tools the tests use. CPU, memory, PID and (optionally) disk limits apply to every container.
* **Grading isolation**: before the tests run in the agent's container, every process the agent left
  running is killed and `/logs/verifier` and `/tests` are recreated. Tasks can instead use Harbor's
  **separate verifier**: only the declared `artifacts` are copied to a fresh container, and the agent's
  container is removed before grading.
* **Toolchain integrity**: in a shared container the Docker daemon (not the container) reports what the
  agent changed; a shadowed or modified shell, Python or pytest, a `sitecustomize.py`, a root-level
  `conftest.py` / `pytest.ini` or an `/etc/ld.so.preload` scores 0. (A test plants a disguised fake `bash`
  that only lies to the tests: without the check it gets reward 1, with it 0.)
* **Clean room** (`reward.clean_room`): the tests also run on the agent's deliverables alone, in a fresh
  container from the task's image, so a score that depended on anything else the agent changed (a Python
  start-up hook, a patched library, a leftover process) is flagged (`check`) or lost (`enforce`). See
  [docs/clean-room.md](docs/clean-room.md).
* **Seeded episodes** (`forge_seed_command`): a task can make new data for every episode from a seed the
  tests share and the agent never sees, so an answer cannot be memorised or copied from another episode.
  See [docs/seeded-episodes.md](docs/seeded-episodes.md).
* **Honeypots** (`reward.honeypots`): decoy files (a fake solution, fake expected outputs) and decoy
  grader commands (`grader`, `show-expected-output`), with a token per episode, reveal an agent that goes
  looking for answers; reports show flagged episodes per task and over training.
* **Read-only files** (`[metadata] forge_readonly`): what the instruction says must not change (specs,
  data, given modules) is recorded when the episode starts and again before grading; a change zeroes the
  reward (`reward.readonly: enforce`, or `flag`). See [docs/clean-room.md](docs/clean-room.md).
* **Mutants** (`solution/mutants/*.sh`): task-specific wrong solutions and known exploits, each with what
  it must fail; `forge audit` runs them and calls the task weak when one survives, so an exploit found once
  stays caught. See [docs/mutants.md](docs/mutants.md).
* **Verifier audit**: `forge audit` tries to pass each task with non-solutions before you train on it.
* **One reward policy** (`forge_rl/reward.py`) for training and evaluation: raw verifier reward → clamped →
  security penalty (touching `/logs/verifier`, the reward files or `/solution` scores 0) → final reward,
  with the reasons recorded for every episode.
* **Validation** proves the grader can say both "yes" (oracle) and "no" (no-op) before a task is used.

See [SECURITY.md](SECURITY.md) for the threat model and its limits.

## Long episodes

Long-horizon tasks fill the context window with tool output. `agent.context` keeps episodes inside it:
repeated lines collapse, `output_budget_chars` shrinks later outputs once an episode has seen enough (both in
evaluation **and** GRPO, so training sees what evaluation sees), and `compaction: elide` replaces older tool
outputs with one-line stubs near the window's limit in forge's own loop (evaluation, `forge collect`). The
report's **Why attempts failed** section (and `forge failures`) shows whether attempts die from context
overflow, timeouts, looping, tool-call errors or wrong solutions, which tells you what to change.

## Bring your own agent

The model is trained inside an **agent**: instructions, task framing, tools and turn budget. The built-in
terminal agent is the default; yours is a small Python class, used unchanged by evaluation, warm-up and
GRPO training:

```python
# plugins.py next to forge.yaml
from forge_rl.agents import Agent, sandbox_tool, host_tool

@sandbox_tool
def search_code(pattern: str, path: str = ".") -> str:
    """Search files for a regular expression.

    Args:
        pattern: Extended regular expression.
        path: Where to search.
    """
    return f"grep -rnE -- {shlex.quote(pattern)} {shlex.quote(path)} | head -n 200"

class CoderAgent(Agent):
    default_tools = ["run_command", "read_file", "write_file", search_code]
    def system_prompt(self, task):
        return "You are a careful senior engineer..."
```

```yaml
agent: {type: plugins:CoderAgent}
reward: {shaping: [plugins:fewer_turns]}   # optional
```

Built-in tools: `run_command`, `read_file`, `write_file`, and `mcp_list_tools` / `mcp_call_tool` for tasks that
ship an MCP server. Tools run in the task container (`sandbox_tool`) or in the forge process (`host_tool`); reward shaping adds
small, clamped deltas on top of the verifier; agents, tools and rewards can be shipped as pip packages
with entry points. Before renting a GPU, `forge check-model <model>` checks that the model's chat template
renders your tools and that TRL and forge-rl can parse its tool calls (Hermes, Qwen3-Coder XML, Mistral,
JSON). Full guide: [docs/agents.md](docs/agents.md); complete example: [examples/custom_agent](examples/custom_agent).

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
  (`reward.penalize_hacking`; the same rule applies in evaluation) and is flagged in the report.
* `train.curriculum: learnability` keeps adjusting which tasks are trained on: each task's success rate is
  tracked from live rollouts and tasks are drawn with weight p(1−p), so groups where every rollout succeeds
  or fails (zero advantage, wasted compute) become rare. Consistent across GPUs; logged to
  `grpo/curriculum.jsonl`.
* `train.sampling: balanced` (the default) weighs task *families*, not tasks: a task with its variants and
  bug-fix tasks gets the same share of draws as a task without any (by default half for the original, a
  quarter each for variants and bug-fix tasks; `train.sampling_shares`), so twenty generated tasks of one
  task do not crowd out the others. Written to `grpo/sampling.json`.
* GPU stages run in separate processes so GPU memory is fully released between the evaluation model,
  the SFT trainer and the GRPO trainer. With several GPUs, training is launched with `accelerate`.

## Trajectory store

Every attempt (evaluation, calibration, teacher demonstrations and every GRPO rollout with its token ids,
tool mask and log-probabilities) is kept in the project's trajectory store, tagged with the task version,
split, policy and reward breakdown. Learn from it without online RL:

```bash
forge collect --endpoint https://my-teacher/v1 --endpoint-model big-model --attempts 4   # teacher attempts
forge collect --model Qwen/Qwen3-4B --attempts 8                                         # self attempts
forge learn sft          # imitate the successes (distillation / rejection-sampling fine-tuning)
forge learn dpo          # prefer successes over failures of the same task
forge eval --adapter runs/learn-sft-.../adapter
```

Only the training split, current task versions and untampered attempts are ever used. Distilling from an API
model: check the provider's terms first; open-weight teachers with permissive licences are the safe choice.
Replay inside GRPO with off-policy correction is next; see [docs/replay.md](docs/replay.md).

## Experiments

Every run measures the base model, the warm-up model (when warm-up ran), every checkpoint and the final
adapter on the same held-out tasks. For seeds and ablations (GRPO vs SFT-only, with or without warm-up,
group size, KL, tools), run several configurations and line them up with `forge compare`, or describe the
whole study in one file and let `forge experiment run` run, continue and summarise it; see
[docs/experiments.md](docs/experiments.md).

## Documentation

* [Writing tasks](docs/tasks.md) · [Milestones, variants and splits](docs/milestones.md) · [Clean-room verification](docs/clean-room.md) · [Seeded episodes](docs/seeded-episodes.md) · [Mutants and bug-fix tasks](docs/mutants.md) · [Importing trajectories](docs/import.md) · [Harbor compatibility](docs/harbor-compatibility.md)
* [Bring your own agent](docs/agents.md) · [Measure any agent over MCP](docs/mcp-server.md) · [Configuration](docs/configuration.md) · [Python API](docs/python-api.md)
* [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md)
* [Trajectory store & replay](docs/replay.md)
* [Google Cloud / AWS](docs/cloud.md) · [Remote Docker host](docs/remote-docker.md) · [Publishing](docs/publishing.md)
* [Arabic quick guide](docs/GUIDE_AR.md) · [Arabic hands-on tutorial](docs/TUTORIAL_AR.md) · [English hands-on tutorial](docs/TUTORIAL_EN.md)

## Development

```bash
pip install -e ".[dev]"
pytest -m "not docker"   # fast tests, no Docker, no GPU
pytest                   # also Docker integration and the CPU training smoke test
ruff check . && mypy
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Status and roadmap

forge-rl 0.3 supports single-container Linux tasks (shared and separate verifiers, healthchecks, task MCP
servers, GPUs for task containers). The training stack is tested end to end on CPU with a tiny model in CI;
**no large GPU training run has been published yet**: that is the next milestone.

Next, in this order:

1. A first real GPU run (Qwen3, single GPU) with the report published here.
2. Scaling through TRL rather than around it: vLLM in server mode on its own GPU, asynchronous GRPO, FSDP /
   DeepSpeed configs, FlashAttention when available.
3. Black-box agents (their own loop) through a token-recording, OpenAI-compatible proxy.
4. Replay of stored trajectories inside GRPO with off-policy correction.
5. Harbor docker-compose environments and an egress proxy for `allowlist` networks.

Containers give isolation, not a hardened security boundary: only run task packages you trust.

A passing verifier is only as trustworthy as its tests. Keep test tasks held out, check the validation
report, and judge progress by the held-out numbers, not by the training reward.

## License

[Apache-2.0](LICENSE)

Built with AI coding assistance (Claude); design, tasks and experiments by Mohamed El Shrbeny.
