# Hands-On forge-rl Tutorial — From Installation to Your First Training Run

> A step-by-step guide for new users. Commands and examples reflect the current forge-rl interface. Check the repository's release notes and README before relying on large GPU configurations or roadmap features.

## What you will learn

By the end of this tutorial, you will know how to:

1. Install forge-rl and prepare Python and Docker.
2. Create an Agent project and understand `forge.yaml`.
3. Prepare Harbor tasks and split them into training and test sets.
4. Validate tasks and check model compatibility before using a GPU.
5. Run the training pipeline and monitor its progress.
6. Read reports, inspect trajectories, and compare experiments.
7. Customize an Agent and its tools, then evaluate the resulting model.

## 1. Understand the architecture first

forge-rl trains the **weights of an open-weight model** inside an Agent scaffold. The scaffold defines the Agent's instructions, tools, turn budget, and how a task is presented. The same scaffold is used during training and evaluation so that the evaluation reflects the way the Agent is actually run.

```mermaid
flowchart TD
    U[User / task] --> H[Agent scaffold]
    H --> P[Model policy]
    P --> L[Open-weight LLM]
    L -->|Response or tool call| H
    H -->|Execute tool| E[Task container]
    E -->|Observation and result| H
    E --> V[Verifier tests]
    V --> R[Reward]
    R --> T[GRPO / SFT]
    T -->|Update model weights| L
```

**Core terminology**

| Term | Meaning |
|---|---|
| Agent scaffold | Instructions, task framing, tools, and turn budget |
| LLM / model | The model whose weights are being trained |
| Harness / loop | The execution loop that coordinates messages, tool calls, and results |
| Task | A practical problem packaged as a Harbor task |
| Verifier | Tests that check the task outcome and produce a reward |
| Rollout / trajectory | One Agent attempt, including messages, tool calls, and its result |
| SFT | Supervised fine-tuning on successful examples |
| GRPO | Reinforcement learning over groups of attempts and their rewards |
| LoRA | A method for training a small adapter instead of updating all model weights |

> **Important:** FlashAttention is not required to run forge-rl, and it is not the distributed-training engine. It is an optimized implementation of the Attention operation used inside some Transformer models. Actual Multi-GPU support depends on model, library versions, and hardware compatibility; CPU CI tests do not demonstrate large-scale GPU performance.

## 2. Requirements

The currently documented baseline requirements are:

- Linux.
- Python 3.10 or newer.
- A working Docker installation that your user can access.
- An NVIDIA GPU and a compatible CUDA driver for model and training stages.
- Enough disk space for model weights, checkpoints, and Docker images.

Check your environment:

```bash
python --version
docker --version
docker info
nvidia-smi
```

Without a GPU, you can still prepare the project and validate tasks where Docker is available, but model execution and training stages require a suitable GPU environment. See the [Cloud guide](cloud.md) and [remote Docker guide](remote-docker.md) for documented runtime options.

## 3. Install forge-rl

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the training and vLLM extras:

```bash
pip install "terminal-forge-rl[train,vllm]"
```

Or install the latest code from this repository:

```bash
pip install "terminal-forge-rl[train,vllm] @ git+https://github.com/mahmedahmed3355/forge-rl"
```

Check that the CLI is available:

```bash
forge --help
forge --version
```

If a GPU-related package or vLLM fails to install, do not randomly change package versions. Record your Python, PyTorch, and CUDA driver versions along with the error, then check compatibility for your environment.

## 4. Create your first project

Create an example project with sample tasks:

```bash
forge init my-agent --examples
cd my-agent
```

The generated project will look approximately like this:

```text
my-agent/
├── forge.yaml
├── tasks/
│   ├── train/
│   └── test/
└── plugins.py              # Add this when customizing your Agent or tools
```

Inspect the machine and project:

```bash
forge doctor
```

This command checks items such as Docker, GPU availability, packages, task folders, Agent configuration, and plugins. Resolve reported errors before moving on to training.

## 5. Understand the train/test split

This is one of the most important rules in an experiment:

- `tasks/train/`: tasks that may be used for calibration and training.
- `tasks/test/`: held-out tasks used to measure generalization; they must not be used for training.

Do not move test tasks into the training split after looking at their results. Doing so breaks the independence of your evaluation.

### Harbor task layout

```text
my-task/
├── task.toml
├── instruction.md
├── environment/
│   └── Dockerfile
├── tests/
│   └── test.sh
└── solution/
    └── solve.sh
```

- `task.toml`: task metadata, resources, timeouts, environment, and verifier settings.
- `instruction.md`: the instructions shown to the Agent.
- `environment/`: the Docker image definition and files needed by the Agent.
- `tests/`: tests that measure the outcome and write the reward.
- `solution/`: a reference solution used to validate the task. It must not be exposed to the Agent.

### Create a task

```bash
forge tasks new fix-nginx-config --category ops --difficulty medium
```

Open the generated files and complete their TODOs. Make sure the verifier checks the **required outcome**, not a specific sequence of commands, and confirm that the reference solution really passes.

You can also import a task suite:

```bash
forge tasks pull https://github.com/ORG/TASKS --path tasks --test-fraction 0.2
forge tasks stats
```

Replace the example URL with a task repository you trust. See the [Writing tasks guide](tasks.md) and [Harbor compatibility guide](harbor-compatibility.md) for details and supported features.

## 6. Validate tasks before training

Run:

```bash
forge validate
```

Validation checks task structure, image builds, reference-solution success, whether doing nothing incorrectly passes, possible leakage of tests or solutions, and similarity between train and test tasks.

Do not ignore a task that fails validation just because the other tasks pass. Fix it or remove it from the experiment, then validate again.

To inspect split statistics:

```bash
forge tasks stats
```

## 7. Choose a model and check compatibility

You can use an open-weight model from Hugging Face or a local directory containing the model weights. For example:

```yaml
model:
  name: Qwen/Qwen3-4B
```

Before renting a GPU or downloading a large model, check tokenizer, chat-template, and tool-call compatibility:

```bash
forge check-model Qwen/Qwen3-4B
```

This check does not run GPU training; it downloads the model configuration and tokenizer files needed for inspection. If the model uses a specific tool-call format, see the [Agents guide](agents.md) and the `model.tool_parser` options.

**About API models:** Models such as GPT, Claude, and Gemini do not expose weights that forge-rl can update directly. They can be used as warm-up teachers or evaluated through an endpoint, but training model weights requires an open-weight model.

## 8. Configure forge.yaml

Start with a small, understandable configuration instead of changing many settings at once:

```yaml
model:
  name: Qwen/Qwen3-4B

agent:
  max_turns: 20
  command_timeout_sec: 120

warmup:
  enabled: auto

train:
  max_steps: 20
  num_generations: 4
  learning_rate: 1.0e-5
  use_vllm: false
  lora:
    enabled: true

eval:
  attempts: 2
  k: [1, 2]
```

This is a small educational example, not a recommended configuration for every GPU or model. You may need to reduce model size, context length, or batch sizes depending on available memory. See the [Configuration reference](configuration.md) for every option and its default.

You can override a setting from the command line without editing the file:

```bash
forge run -s train.max_steps=10 -s model.name=Qwen/Qwen3-4B
```

## 9. Run your first experiment

After `forge doctor`, `forge validate`, and `forge check-model` succeed, run:

```bash
forge run
```

The main stages are:

```mermaid
flowchart TD
    A[Validate tasks] --> B[Baseline on test]
    B --> C[Calibrate on train]
    C --> D[Warm-up SFT when needed]
    D --> E[GRPO training]
    E --> F[Evaluate checkpoints on test]
    F --> G[Report]
```

| Stage | Purpose |
|---|---|
| validate | Confirm that tasks can be graded |
| baseline | Measure the model before training on the held-out test set |
| calibrate | Identify training tasks where the model still has room to learn |
| warm-up | Run SFT on successful attempts when needed |
| train | Run multi-turn GRPO training |
| evaluate | Measure checkpoints on the held-out test set |
| report | Generate the results report |

Training can take time and consume GPU resources. Start small and confirm the full workflow before increasing `max_steps`.

## 10. Monitor and resume a run

During or after a run:

```bash
forge status
forge report --open
```

If a run is interrupted, use:

```bash
forge resume
```

If containers remain after an unexpected crash:

```bash
forge cleanup
```

Do not delete `runs/` or `.forge/` before saving anything you need; these directories may contain checkpoints, run state, and trajectories.

## 11. Read the report correctly

The report is normally written to:

```text
runs/<run-name>/report/
├── report.html
├── report.md
└── report.json
```

Pay attention to:

- Base-model performance compared with post-training performance.
- Results on **held-out test tasks**, not training reward alone.
- Results by task category and by individual task.
- The learning curve across checkpoints.
- Timeouts, turn-limit endings, and reward-hacking flags.
- Confidence intervals and sample size. Do not treat a small difference from a handful of attempts as conclusive evidence of improvement.

## 12. Customize an Agent and add tools

You can replace the default Agent with a Python class. Create `plugins.py` next to `forge.yaml`:

```python
from forge_rl.agents import Agent


class CoderAgent(Agent):
    name = "coder"
    default_tools = ["run_command", "read_file", "write_file"]

    def system_prompt(self, task):
        return (
            "You are a careful senior engineer. "
            "Inspect files before editing and test your changes."
        )

    def user_prompt(self, task):
        return f"[{task.category}] {task.instruction}"

    @property
    def max_turns(self):
        return 30
```

Connect it in `forge.yaml`:

```yaml
agent:
  type: plugins:CoderAgent
```

Then check model compatibility again:

```bash
forge doctor
forge check-model Qwen/Qwen3-4B
```

You can also add a `sandbox_tool` that runs inside the task container, or a `host_tool` that runs in the forge process. Review the security and signature examples in the [Agents guide](agents.md) before writing custom tools.

## 13. Trajectory Store and learning from attempts

forge-rl stores evaluation, calibration, warm-up, and GRPO attempts in the project trajectory store:

```bash
forge traj stats
forge traj ls
forge traj show <trajectory-id>
```

You can export training examples:

```bash
forge traj export successes.jsonl --format sft
forge traj export preferences.jsonl --format pairs
```

You can also collect attempts from a teacher and train an adapter with SFT or DPO:

```bash
forge collect --teacher
forge learn sft
forge learn dpo
```

See the [Trajectory Store guide](replay.md) for export formats and attempt-selection rules. Review the teacher provider's terms before using its outputs.

## 14. Compare experiments

Do not rely on a single run. Try multiple seeds or change one setting at a time:

```bash
for seed in 1 2 3; do
  forge run --name seed-$seed -s train.seed=$seed
done

forge compare seed-1 seed-2 seed-3
```

For a fair comparison, keep the test set and other settings fixed where possible. Do not report only the best run while ignoring the others. See the [Experiments guide](experiments.md).

## 15. Export and serve the model

After training, you can merge LoRA and export the model:

```bash
forge export
```

To serve the trained model using vLLM:

```bash
forge serve
```

Review the command output and generated `agent.json`; serving requires model- and GPU-appropriate settings. A closed API model cannot be exported or have its weights merged.

## 16. Common issues

| Problem | First thing to check |
|---|---|
| Docker is unavailable | Run `docker info`; check user permissions and the Docker service |
| GPU is not visible | Check `nvidia-smi`, driver compatibility, and the PyTorch environment |
| A task fails validation | Read the task validation report and inspect Dockerfile, oracle, and test.sh |
| The model does not call tools | Run `forge check-model`; inspect `model.tool_parser` and the chat template |
| CUDA out of memory | Use a smaller model or reduce context length and batch size; review LoRA settings |
| Training does not improve results | Inspect rewards, task diversity, success rates, and trajectories; compare on held-out test tasks |
| A run was interrupted | Run `forge status`, fix the underlying issue, then use `forge resume` |

## 17. Current limitations and maturity

Before planning a production experiment, review the Status and roadmap section in the README. Distinguish between:

- Code or configuration that can launch a training stage.
- A CPU smoke test passing in CI.
- A successful run on one or more physical GPUs.
- Demonstrated scaling to multiple nodes.

These are different levels of validation. The presence of Accelerate or vLLM configuration alone does not prove that every Multi-GPU or Multi-Node scenario has been tested on real hardware.

## Project documentation

- [Main README](../README.md)
- [Arabic quick guide](GUIDE_AR.md)
- [Arabic hands-on tutorial](TUTORIAL_AR.md)
- [Architecture](architecture.md)
- [Configuration](configuration.md)
- [Agents and tools](agents.md)
- [Writing tasks](tasks.md)
- [Harbor compatibility](harbor-compatibility.md)
- [Experiments](experiments.md)
- [Trajectory Store](replay.md)
- [Cloud](cloud.md) · [Remote Docker](remote-docker.md)
