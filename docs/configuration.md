# Configuration reference

`forge.yaml` lives in the project root. Every key is optional. Unknown keys are rejected with a
"did you mean" hint. Override anything from the command line with `-s section.key=value`.

When a run starts, the resolved configuration (with absolute paths and the chosen model) is saved to
`runs/<run>/config.yaml`; `forge resume` always uses that copy, so editing `forge.yaml` never changes a
run that is already in progress.

## model

| key | default | meaning |
|---|---|---|
| `name` | `auto` | HF model id or local path. `auto` picks Qwen3-0.6B / 1.7B / 4B / 8B from the largest GPU's memory (<20 / 20+ / 40+ / 70+ GB). |
| `chat_template_kwargs` | `null` | Extra chat-template arguments. `null` disables thinking for Qwen3 (`enable_thinking: false`). |
| `dtype` | `auto` | `auto`, `bfloat16`, `float16` or `float32`. |
| `max_model_len` | `32768` | Context length for generation; episodes that outgrow it end as `context_exceeded`. |

## agent

| key | default | meaning |
|---|---|---|
| `max_turns` | `30` | Tool calls per episode (also TRL's `max_tool_calling_iterations`). |
| `command_timeout_sec` | `120` | Per-command limit; a timed-out command is killed and reported to the agent. The task's `[agent].timeout_sec` caps the whole episode. |
| `max_output_chars` | `4000` | Command output shown to the agent (head and tail kept). |
| `max_tokens_per_turn` | `2048` | Generation limit per assistant turn (evaluation / warm-up). |
| `temperature` | `0.7` | Sampling temperature for training rollouts and calibration. |
| `system_prompt` | `null` | Replace the built-in terminal-agent prompt. |

## sandbox

| key | default | meaning |
|---|---|---|
| `max_concurrency` | `8` | Containers running at the same time (validation, evaluation). |
| `default_cpus` / `default_memory_mb` | `2.0` / `4096` | Used when a task does not set `cpus` / `memory_mb`. |
| `pids_limit` | `1024` | Process limit per container. |
| `network` | `task` | `task` respects each task's `network_mode`; `none` cuts the network for every task. Many Terminal-Bench test scripts download `uv`/`pytest` and need the network. |
| `default_user` | `null` | User for agent commands when the task does not set `[agent].user`. |
| `docker_bin` | `docker` | Docker CLI to call (`podman` works for most tasks). |

## validation

| key | default | meaning |
|---|---|---|
| `oracle_runs` | `2` | The oracle must reach reward 1.0 on every run (catches flaky graders). |
| `check_nop` | `true` | Grade an untouched environment; it must score 0. |
| `allow_unverified` | `false` | Use tasks that have no `solution/solve.sh`. |
| `similarity_threshold` | `0.85` | Character 5-gram Jaccard similarity between a test and a train instruction that counts as contamination. |
| `use_cache` | `true` | Reuse passing results for unchanged tasks (`.forge/validation_cache.json`). |

## calibration

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | Run the base model on the training tasks before training. |
| `attempts` | `4` | Attempts per training task. |
| `drop_always_solved` | `true` | Drop tasks the base model always solves (no learning signal). |
| `drop_never_solved` | `false` | Drop tasks it never solves. Off by default: GRPO samples more often than calibration and may still find successes. |

## warmup

| key | default | meaning |
|---|---|---|
| `enabled` | `auto` | `auto` runs SFT warm-up when the calibration pass rate is below `auto_threshold`; `true` / `false` force it. |
| `auto_threshold` | `0.2` | See above. |
| `teacher.base_url`, `teacher.model`, `teacher.api_key_env` | `null` | A stronger model behind any OpenAI-compatible API used to collect demonstrations. Without a teacher, warm-up imitates the base model's own successful calibration attempts. |
| `attempts_per_task` | `4` | Teacher attempts per training task. |
| `epochs`, `learning_rate`, `max_length`, `batch_size`, `gradient_accumulation_steps` | `2`, `1e-4`, `16384`, `1`, `8` | SFT hyper-parameters (LoRA, then merged into the weights). |
| `assistant_only_loss` | `true` | Train only on the agent's own tokens (falls back to the full conversation if the chat template cannot mark them). |

Only trajectories that passed the real tests, ended normally and carry no severe reward-hacking flag are
used, at most two (the shortest) per task.

## train (GRPO)

| key | default | meaning |
|---|---|---|
| `max_steps` | `300` | Optimizer steps. |
| `learning_rate` | `1e-5` | LoRA learning rate. |
| `num_generations` | `8` | Rollouts per task in a GRPO group. |
| `prompts_per_step` | `4` | Distinct tasks per step (batch = `prompts_per_step × num_generations` episodes). |
| `micro_batch_size` | `4` | Episodes per forward/backward pass; gradient accumulation is derived. |
| `max_completion_length` | `16384` | Tokens of a whole episode (all turns and tool outputs). |
| `save_steps` | `25` | Checkpoint interval; every checkpoint is evaluated (see `eval.checkpoint_stride`). |
| `beta` | `null` | KL coefficient; `null` keeps the TRL default. |
| `use_vllm`, `vllm_mode`, `vllm_gpu_memory_utilization` | `true`, `colocate`, `0.35` | Rollout generation. `server` mode needs `trl vllm-serve` running separately. |
| `penalize_hacking` | `true` | Reward 0 for rollouts that touch the grader or the reference solution. |
| `report_to` | `none` | `wandb`, `trackio`, `tensorboard`. |
| `lora.*` | r 32, alpha 64, dropout 0.05, `all-linear` | Set `lora.enabled: false` for full fine-tuning. |
| `trl_args` | `{}` | Passed directly to `trl.GRPOConfig` (e.g. `loss_type`, `epsilon`, `warmup_ratio`). |

## eval

| key | default | meaning |
|---|---|---|
| `attempts` | `4` | Attempts per held-out task. |
| `k` | `[1, 4]` | pass@k values to report (unbiased estimator). |
| `temperature` | `0.7` | Sampling temperature for evaluation. |
| `success_threshold` | `1.0` | Reward counted as a solved attempt. |
| `backend` | `auto` | `vllm` if installed and a GPU is present, else `hf`. |
| `checkpoint_stride` | `1` | Evaluate every Nth checkpoint (the final adapter is always evaluated). |

## paths

`train_tasks` (`tasks/train`), `test_tasks` (`tasks/test`), `runs_dir` (`runs`), `cache_dir` (`.forge`).

## All defaults

```yaml
model:
  name: auto
  chat_template_kwargs: null
  dtype: auto
  max_model_len: 32768
agent:
  max_turns: 30
  command_timeout_sec: 120
  max_output_chars: 4000
  max_tokens_per_turn: 2048
  temperature: 0.7
  system_prompt: null
sandbox:
  backend: docker
  docker_bin: docker
  max_concurrency: 8
  default_cpus: 2.0
  default_memory_mb: 4096
  pids_limit: 1024
  network: task
  default_user: null
validation:
  oracle_runs: 2
  check_nop: true
  allow_unverified: false
  similarity_threshold: 0.85
  use_cache: true
calibration:
  enabled: true
  attempts: 4
  drop_always_solved: true
  drop_never_solved: false
warmup:
  enabled: auto
  auto_threshold: 0.2
  attempts_per_task: 4
  teacher:
    base_url: null
    model: null
    api_key_env: OPENAI_API_KEY
  epochs: 2.0
  learning_rate: 0.0001
  max_length: 16384
  batch_size: 1
  gradient_accumulation_steps: 8
  assistant_only_loss: true
train:
  max_steps: 300
  learning_rate: 1.0e-05
  num_generations: 8
  prompts_per_step: 4
  micro_batch_size: 4
  max_completion_length: 16384
  save_steps: 25
  beta: null
  use_vllm: true
  vllm_mode: colocate
  vllm_gpu_memory_utilization: 0.35
  gradient_checkpointing: true
  mask_truncated_completions: true
  penalize_hacking: true
  report_to: none
  seed: 42
  lora:
    enabled: true
    r: 32
    alpha: 64
    dropout: 0.05
    target_modules: all-linear
  trl_args: {}
eval:
  attempts: 4
  k:
  - 1
  - 4
  temperature: 0.7
  success_threshold: 1.0
  backend: auto
  checkpoint_stride: 1
  bootstrap_samples: 2000
paths:
  train_tasks: tasks/train
  test_tasks: tasks/test
  runs_dir: runs
  cache_dir: .forge
```
