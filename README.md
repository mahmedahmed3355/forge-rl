# Forge-RL

**Forge-RL** is an extensible RLVR (Reinforcement Learning with Verifiable Rewards) research framework for training language models on engineering tasks with executable verifiers.

> Status: functional MVP in active development. Single-turn task loading, model generation, verifier-backed rollouts, GRPO/SFT entry points, and held-out evaluation are implemented. Agentic container environments and production-grade isolation are not yet implemented.

## Architecture

```text
tasks/train ──► Task Loader ──► Prompt + Agent ──► Completion
                                                    │
                                                    ▼
                                            Task Verifier
                                                    │
                                                    ▼
                                                Reward
                                                    │
                                                    ▼
                                               GRPO update

tasks/eval ──► same rollout/verifier path ──► Pass@k report
```

## Components

| Module | Responsibility |
|---|---|
| `src/task_loader.py` | Parse and validate task packages |
| `src/agent.py` | Hugging Face and optional vLLM generation adapters |
| `src/harness.py` | Single-turn rollout and grouped sampling |
| `src/reward.py` | Execute task verifier and normalize reward |
| `src/train.py` | TRL GRPO fine-tuning with verifier reward |
| `src/sft.py` | Optional oracle-based supervised warm-up |
| `src/evaluate.py` | Held-out Pass@k and per-domain report |
| `src/env.py` | Reserved for future sandboxed multi-step environments |

## Requirements

- Python 3.10+
- PyTorch 2.4+
- CUDA toolkit and a compatible NVIDIA GPU for CUDA tasks
- Hugging Face access to the selected model
- vLLM is optional and used for inference rollouts; GRPO training currently uses the HF backend

Install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install pytest
```

For CUDA task execution, install the CUDA toolkit matching your driver/PyTorch environment and verify `nvcc` is on PATH.

## Task contract

Each task is a self-contained directory:

```text
<task_id>/
├── task.toml
├── instruction.md
├── solution/solve.sh       # optional trusted oracle
└── tests/                  # verifier and supporting files
```

Example manifest:

```toml
id = "example-cuda-vecadd"
domain = "cuda"
difficulty = "easy"
split = "train"
verify_cmd = "bash tests/run_verify.sh"
oracle_cmd = "bash solution/solve.sh"
answer_file = "vec_add.cu"
timeout_seconds = 180
```

The verifier receives these environment variables:

- `FORGE_ANSWER_PATH`: absolute path to the generated artifact.
- `FORGE_TASK_ID`: task identifier.

A verifier must exit with status 0 and print a numeric reward in the range [0, 1] as its final non-empty stdout line. A task package is executable code: only run trusted tasks. The current subprocess runner enforces a timeout, **not a security sandbox**. Do not run untrusted task packages on a machine with secrets or privileged access.

## Run

```bash
# Validate task packages and run unit tests
pytest -q

# Optional oracle warm-up
bash scripts/run_sft.sh config/default.yaml

# GRPO fine-tuning
bash scripts/run_rl.sh config/default.yaml

# Evaluate on held-out tasks (Pass@4 by default)
bash scripts/run_eval.sh config/default.yaml
```

To use the CUDA-oriented example configuration:

```bash
bash scripts/run_rl.sh config/example_cuda.yaml
```

The CUDA example requires `nvcc` and a usable NVIDIA GPU. The regular Python contract tests do not require a GPU.

## Configuration

See `config/default.yaml`. Important fields:

- `model.name`: Hugging Face model id or local model path.
- `model.backend`: `hf` or `vllm` for inference. GRPO currently requires `hf`.
- `model.num_samples`: number of completions sampled per prompt.
- `lora.*`: PEFT LoRA settings.
- `train.*`: GRPO optimization settings.
- `paths.*`: train/eval split and output directories.

## Evaluation protocol

Training and evaluation tasks must be disjoint. Forge-RL refuses to report a score when the evaluation split is empty. Pass@k marks a task solved if any of its k attempts receives reward 1.0. Reports include task-level results and per-domain breakdowns and are written to `outputs/evaluation.json`.

## Current limitations / roadmap

- [x] Task manifest and instruction loading
- [x] HF/vLLM generation adapter
- [x] Single-turn grouped rollouts
- [x] Timeout-bounded verifier execution and numeric reward parsing
- [x] GRPO and SFT training entry points
- [x] Held-out Pass@k evaluation
- [ ] Container/OS-level verifier sandbox with CPU, memory, process and filesystem limits
- [ ] Isolated per-rollout workspaces and artifact provenance
- [ ] Multi-step Gymnasium environment and tool-use trajectory training
- [ ] Performance-aware and multi-objective rewards
- [ ] Experiment tracking, checkpoint evaluation and reproducibility metadata
- [ ] End-to-end GPU CI

## Research integrity

A passing verifier is only as trustworthy as its tests. Use independent hidden tests, validate oracle and no-op controls, prevent train/eval contamination, and report uncertainty across seeds. Do not interpret a rising training reward as evidence of generalization without held-out evaluation.
