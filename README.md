# forge-rl

A small, pluggable **RLVR (Reinforcement Learning with Verifiable Rewards)** trainer.
Bring your own **tasks** (Terminal-Bench / Harbor style, each with a verifier) and your
own **agent** (any HF model), and this repo trains the agent on your tasks and benchmarks it.

> The heavy RL lifting is done by an existing framework (**TRL `GRPOTrainer`** + **LoRA**).
> This repo is the thin orchestration layer that wires *your tasks* + *your model* into it.

---

## The pipeline (one flow)

```
tasks/train  ──►  harness.rollout(agent, task)  ──►  (trajectory, reward)  ──►  GRPOTrainer (update weights)
                        │  agent.py  → generates attempt (vLLM/HF backend)
                        │  env.py    → environment (Gymnasium-style, for agentic tasks)
                        │  reward.py → runs the task verifier → reward (1/0)
tasks/eval   ──►  harness.rollout(agent, task)  ──►  Pass@k
```

## Which piece lives where

| Concept | File | Job |
|---|---|---|
| Terminal-Bench tasks (**your work**) | `tasks/train`, `tasks/eval` | problem + verifier |
| Harness (the engine) | `src/harness.py` | run agent against a task → `(trajectory, reward)` |
| Environment (Gymnasium) | `src/env.py` | step/reset interface for agentic tasks |
| Agent loader (+ vLLM) | `src/agent.py` | load model, generate (vLLM fast / HF fallback) |
| Reward (verifier) | `src/reward.py` | run a task's verifier → normalized reward |
| RL training (TRL/GRPO) | `src/train.py` | rollouts → update weights |
| Evaluation | `src/evaluate.py` | held-out tasks → Pass@k |
| SFT warm-up (optional) | `src/sft.py` | fine-tune on oracle solutions first |

## Tools used

- **TRL** (`GRPOTrainer`) — the RLVR algorithm + weight updates
- **PEFT / LoRA** — light training on a single GPU (Kaggle/Colab)
- **Transformers** — load the model (e.g. small Qwen)
- **vLLM** (optional) — fast rollout generation
- **Gymnasium** — environment interface for agentic (multi-step) tasks

> Not needed for a small demo: Kubernetes / distributed training. Those belong to whoever
> runs this at production scale (the lab), not to the task author. `train.py` can still scale
> later via `accelerate` / DeepSpeed, but that is an operator concern.

## Usage

```bash
pip install -r requirements.txt

# 1) drop your tasks into tasks/train and tasks/eval  (see the example task)
# 2) set your model in config/default.yaml
# 3) run:
bash scripts/run_sft.sh     # optional warm-up
bash scripts/run_rl.sh      # RL training on tasks/train
bash scripts/run_eval.sh    # benchmark on tasks/eval  → Pass@k
```

## Task contract (what makes it pluggable)

Every task is a folder under `tasks/train/` or `tasks/eval/`:

```
<task_id>/
├── task.toml            # id, domain, difficulty, split, verify_cmd
├── instruction.md       # the prompt shown to the agent
├── environment/         # (agentic only) setup / Dockerfile
├── solution/solve.sh    # oracle (optional: used by SFT + sanity checks)
└── tests/verify.*       # the verifier → prints a reward (or exit code)
```

A valid task must satisfy the two controls:
- **oracle scores 1.0** — the reference solution passes the verifier
- **no-op scores 0.0** — the untouched starting state fails
