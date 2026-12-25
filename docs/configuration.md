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
| `adapter` | `null` | Start from an existing LoRA adapter (local folder with `adapter_config.json`, or a Hugging Face repo id). Merged into `name` once per run (`runs/<run>/start-model`); baseline measures base + adapter and training continues from it. With `name: auto`, the base model is read from the adapter. |
| `tool_parser` | `auto` | How tool calls are read from text when TRL does not know the chat template: `auto`, `hermes`, `qwen3_coder`, `mistral`, `json`. `forge check-model` tells you which one fits. |

## agent

| key | default | meaning |
|---|---|---|
| `type` | `terminal` | The agent: `terminal` (built-in), `module:Class`, or an installed plugin's name. See [agents.md](agents.md). |
| `max_turns` | `30` | Tool calls per episode (also TRL's `max_tool_calling_iterations`). An agent class may lower it. |
| `command_timeout_sec` | `120` | Per-command limit; a timed-out command is killed and reported to the agent. The task's `[agent].timeout_sec` caps the whole episode. |
| `max_output_chars` | `4000` | Command output shown to the agent (head and tail kept). |
| `max_tokens_per_turn` | `2048` | Generation limit per assistant turn (evaluation / warm-up). |
| `temperature` | `0.7` | Sampling temperature for training rollouts and calibration. |
| `system_prompt` | `null` | Replace the built-in terminal-agent prompt. |
| `tools` | agent's `default_tools` | Tools the agent may call: `run_command`, `read_file`, `write_file`, or plugin tools (`module:tool`, entry-point names). The same list is used in warm-up, training and evaluation. See [agents.md](agents.md#2-add-tools). |

### agent.context (long episodes)

| key | default | meaning |
|---|---|---|
| `collapse_repeats` | `true` | Collapse runs of identical lines, and of lines that differ only in numbers (progress bars, counters), into one line plus "[repeated N more times]". Evaluation and GRPO alike. |
| `output_budget_chars` | `0` | Total tool output an episode may receive (0 = unlimited). Past it, each output is cut to `min_output_chars`. Evaluation and GRPO alike: the way to keep long GRPO episodes inside `train.max_completion_length`. |
| `min_output_chars` | `600` | Per-output limit once the budget is spent. |
| `compaction` | `none` | `elide`: when the conversation nears `compact_at` × `model.max_model_len`, older tool outputs become one-line stubs (the instructions, every tool call and the last `keep_recent_turns` turns stay). Applies to evaluation, `forge collect` and warm-up data, not to GRPO rollouts (TRL keeps the whole conversation). Override `Agent.compact()` for another strategy. |
| `compact_at` | `0.75` | Share of the context window that triggers compaction. |
| `keep_recent_turns` | `6` | Turns whose output is never elided. |

## sandbox

| key | default | meaning |
|---|---|---|
| `max_concurrency` | `8` | Containers running at the same time (validation, evaluation). |
| `default_cpus` / `default_memory_mb` | `2.0` / `4096` | Used when a task does not set `cpus` / `memory_mb`. |
| `pids_limit` | `1024` | Process limit per container. |
| `network` | `task` | `task` respects each task's `network_mode`; `none` cuts the network for every task. Many Terminal-Bench test scripts download `uv`/`pytest` and need the network. |
| `default_user` | `null` | User for agent commands when the task does not set `[agent].user`. |
| `security` | `standard` | `standard`: drop the Linux capabilities an agent does not need (keeps CHOWN, DAC_OVERRIDE, FOWNER, FSETID, KILL, SETGID, SETUID, SETPCAP, NET_BIND_SERVICE) and set `no-new-privileges`. `strict`: also run the agent as uid 1000 when the task names no user, so it cannot modify system files or the tools the tests use. `off`: Docker defaults. |
| `stop_agent_processes` | `true` | Before grading in the agent's container, kill every process the agent left running, so nothing it controls can rewrite files or the reward while the tests run. A task that needs a live service opts out with `forge_keep_processes = true` in `[metadata]`. |
| `storage_mb` | `0` | Disk quota per container (`--storage-opt size=`); only works on storage drivers that support quotas (overlay2 on xfs with pquota, btrfs, zfs). |
| `image_entrypoint` | `keep` | Keep the image's `ENTRYPOINT` (Harbor behaviour: it may start the task's services or MCP server) and pass the keep-alive as its command. `override` replaces it with a plain shell. |
| `task_gpus` | `null` | GPU devices task containers may use (`["0", "1"]`); tasks with `[environment].gpus` get whole devices, one container per device. `null`: every GPU `nvidia-smi` shows on this machine (none when `docker_host` is set: then `--gpus N` is passed as is); `[]`: none. |
| `episode_seed` | `null` | Seeded tasks (`[metadata] forge_seed_command`): `null` gives every episode a new random `FORGE_SEED`; a number uses that seed every time, to reproduce an episode. See [seeded-episodes.md](seeded-episodes.md). |
| `docker_bin` | `docker` | Docker CLI to call (`podman` works for most tasks). |
| `docker_host` | `null` | Run the containers on another machine, e.g. `ssh://forge-docker` (sets `DOCKER_HOST`). For a GPU machine that cannot run Docker, see [remote-docker.md](remote-docker.md). |

## validation

| key | default | meaning |
|---|---|---|
| `oracle_runs` | `2` | The oracle must reach reward 1.0 on every run (catches flaky graders). |
| `check_nop` | `true` | Grade an untouched environment; it must score 0. |
| `allow_unverified` | `false` | Use tasks that have no `solution/solve.sh`. |
| `similarity_threshold` | `0.85` | Character 5-gram Jaccard similarity between a test and a train instruction that counts as contamination. |
| `use_cache` | `true` | Reuse passing results for unchanged tasks (`.forge/validation_cache.json`). |
| `harbor_allow_lint` | `[unpinned-image, shared-verifier]` | Harbor lint rules a task may break under `forge validate --harbor` (recommendations, not errors). |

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
| `data` | `null` | A JSONL file of warm-up rows made by `forge import`: the warm-up trains on it instead of collecting demonstrations, and runs unless `enabled` is `false`. See [import.md](import.md). |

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
| `use_vllm`, `vllm_mode`, `vllm_gpu_memory_utilization` | `true`, `colocate`, `0.35` | Rollout generation. `server` mode needs a vLLM server started separately (`VLLM_SERVER_DEV_MODE=1 vllm serve ...`). |
| `curriculum` | `uniform` | `learnability`: draw training tasks with weight p(1−p) from live success rates (prior from calibration), so fewer GRPO groups have zero advantage. Logged to `grpo/curriculum.jsonl` and as `curriculum/*` metrics. |
| `curriculum_min_weight`, `curriculum_decay` | `0.05`, `0.9` | Floor on a task's weight (solved and unsolved tasks are still revisited) and how fast old results fade. |
| `sampling` | `balanced` | How generated tasks weigh against the tasks they come from. `balanced`: every family (a task with its variants and bug-fix tasks) gets the same share of draws, so 20 bug-fix tasks of one task do not crowd out the others; `uniform`: every task alike. With no generated tasks both are the same. Written to `grpo/sampling.json`; the curriculum multiplies these weights by its own. |
| `sampling_shares` | `{original: 0.5, variant: 0.25, bugfix: 0.25}` | Inside a family, the share of each kind (split evenly inside a kind); a kind the family lacks gives its share to the others. `bugfix: 0` trains without bug-fix tasks. |
| `report_to` | `none` | `wandb`, `trackio`, `tensorboard`. |
| `lora.*` | r 32, alpha 64, dropout 0.05, `all-linear` | Set `lora.enabled: false` for full fine-tuning. |
| `trl_args` | `{}` | Passed directly to `trl.GRPOConfig` (e.g. `loss_type`, `epsilon`, `warmup_ratio`). |

## reward

One reward policy for training **and** evaluation (`forge_rl/reward.py`): the verifier's reward is
clamped to [0, 1], optional shaping deltas are added (and the result clamped again), then a security
penalty applies. Every episode records the raw verifier value, the
penalty, the final reward and the reasons.

| key | default | meaning |
|---|---|---|
| `penalize_hacking` | `true` | Final reward 0 when the episode touched the grader's files (`/logs/verifier`, reward files) or the reference solution (`/solution`). |
| `integrity_check` | `true` | Shared verifier: zero the reward when the agent tampered with the grader's tools (Docker-side file diff; see `forge_rl/env/integrity.py`). A task that must change them sets `forge_toolchain_changes_expected = true` in `[metadata]`. |
| `milestones` | `mean` | For tasks that declare `forge_milestones` and write one score per milestone to `reward.json` (no `reward` key): `mean` (share of milestones passed), `gated` (share passed in order from the first: a later milestone counts only when every earlier one passed) or `all` (1 only when all pass). See [milestones.md](milestones.md). |
| `clean_room` | `off` | Shared-verifier tasks: also run the tests on the deliverables alone (`[metadata] forge_deliverables`, else the work dir) in a fresh container from the task image. `check` flags a score that passes only in the agent's container (`passes_only_in_agent_container`); `enforce` also makes the clean room's score the reward. See [clean-room.md](clean-room.md). |
| `honeypots` | `false` | Plant decoy files (fake reference solution, expected outputs, previous run) and two fake grader commands (`grader`, `show-expected-output`) with a per-episode token; reading, opening, copying or running one is a suspicious flag (`honeypot_read`, `honeypot_opened`, `honeypot_used`, `honeypot_grader`). See [clean-room.md](clean-room.md#honeypots). |
| `readonly` | `enforce` | Files a task lists in `[metadata] forge_readonly` are compared before and after the agent's turn. `enforce`: a change (`readonly_modified`) is severe and zeroes the reward; `flag`: suspicious, reported only; `off`: no check. See [clean-room.md](clean-room.md#read-only-files). |
| `shaping` | `[]` | Reward-shaping functions (`module:function` or entry-point names) that add a small delta to the verifier reward; the result is clamped to [0, 1] before the security penalty. `success` and pass@k still come from the verifier. See [agents.md](agents.md#3-reward-shaping-optional). |

## audit

`forge audit` runs non-solutions against every task (see [tasks.md](tasks.md#audit-can-the-tests-be-passed-without-solving-the-task)).

| key | default | meaning |
|---|---|---|
| `weak_threshold` | `0.5` | A non-solution scoring at least this marks the task weak. |
| `partial_threshold` | `0.05` | Above this (and below weak): the task gives partial credit to a non-solution. |

## learn

`forge collect` and `forge learn sft|dpo` (offline learning from the trajectory store). SFT reuses
`warmup.*` (epochs, learning rate, max length, batch) and `train.lora`.

| key | default | meaning |
|---|---|---|
| `sources` | `[teacher, self, warmup, calibration, eval, grpo]` | Which stored attempts may be learned from (always training split only). |
| `max_per_task` | `4` | Successful examples (SFT) or pairs (DPO) per task, shortest first. |
| `dpo_beta`, `dpo_learning_rate`, `dpo_epochs`, `dpo_max_length` | `0.1`, `2e-5`, `1`, `16384` | DPO settings. |

## replay

The trajectory store ([replay.md](replay.md)).

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | Record every evaluation, calibration, warm-up and GRPO attempt in `paths.trajectory_store`. |
| `capture_grpo` | `true` | Record GRPO rollouts with completion token ids, tool mask, advantage and sampling log-probs (vLLM). |
| `store_prompt_ids` | `false` | Also store prompt token ids (large; prompts can be re-tokenized from the messages). |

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

`train_tasks` (`tasks/train`), `test_tasks` (`tasks/test`), `runs_dir` (`runs`), `cache_dir` (`.forge`), `trajectory_store` (`.forge/trajectories`).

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
  tools:
  - run_command
sandbox:
  backend: docker
  docker_bin: docker
  docker_host: null
  max_concurrency: 8
  default_cpus: 2.0
  default_memory_mb: 4096
  pids_limit: 1024
  network: task
  default_user: null
  security: standard
  stop_agent_processes: true
  storage_mb: 0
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
  data: null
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
  report_to: none
  seed: 42
  lora:
    enabled: true
    r: 32
    alpha: 64
    dropout: 0.05
    target_modules: all-linear
  trl_args: {}
reward:
  penalize_hacking: true
  integrity_check: true
  milestones: mean
  clean_room: off
  honeypots: false
  readonly: enforce
  shaping: []
replay:
  enabled: true
  capture_grpo: true
  store_prompt_ids: false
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
  trajectory_store: .forge/trajectories
```
