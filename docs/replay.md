# Trajectory Replay & Learning

Online GRPO uses each attempt for one update and throws it away. forge-rl keeps every attempt so it can
be learned from again, analysed, and exported, without breaking the assumptions that make RL updates
correct.

## Phase 1 (available): the trajectory store

Every attempt is recorded in the project's store (`paths.trajectory_store`, default `.forge/trajectories`),
shared by all runs:

| source | what |
|---|---|
| `eval` | baseline, warm-up model, every checkpoint and the final model on held-out tasks |
| `calibration` | the base model on the training tasks |
| `warmup` | teacher demonstrations |
| `grpo` | **every GRPO rollout**, captured from inside TRL's trainer |

Each record carries what correct reuse needs:

* the conversation (system prompt, task, every tool call and tool output, the final answer);
* the reward breakdown (raw verifier reward, penalty, final reward, reasons) and reward-hacking flags;
* the task's **content hash**: when a task changes, its old trajectories become stale and are skipped;
* the split: test-task trajectories are never handed out for training;
* which policy produced it (run, source, training step);
* for GRPO rollouts: completion token ids, TRL's tool mask (model tokens vs tool output), the group
  advantage, and the sampling log-probabilities when generation ran on vLLM.

```bash
forge traj stats                      # attempts / successes / sources per task (current task versions)
forge traj ls --task fix-script --failed
forge traj show 3fa2c9                # reward breakdown and the whole conversation
forge traj export rft.jsonl --format sft      # successful conversations (rejection-sampling fine-tuning)
forge traj export prefs.jsonl --format pairs  # best success vs worst failure per task (DPO / KTO)
forge traj export all.jsonl --format raw
```

Exports default to the **safe training pool**: training split, current task versions, no tampered
episodes, duplicates collapsed. `--include-test` exists for analysis and prints a warning.

Storage: append-only JSONL shards (one per run, source and process) plus a SQLite index with the byte
offset of every record. Several processes can write at once; later, several machines can write their own
shards and share the index format.

## Why not train on old trajectories with the GRPO loss directly

GRPO is on-policy: its update assumes the samples came from the current model. A trajectory from 200
steps ago came from a different model; using it unchanged biases the update and can slowly destabilise
training. Correct reuse means one of:

| method | uses | phase |
|---|---|---|
| **RFT / expert iteration**: supervised fine-tuning on verified successes, repeated during training | successes | 2 |
| **DPO / KTO** on success vs failure of the same task version: failures teach what to avoid | pairs | 2 |
| **Replay inside GRPO** with importance-sampling correction (stored sampling log-probs, clipping, a maximum age), e.g. inserting a past success into a group where every fresh rollout failed | both | 3 |

## Phase 2 (available): learning from the store

```bash
forge collect --teacher                 # warmup.teacher (any OpenAI-compatible API) attempts the training tasks
forge collect --model PATH --attempts 8 # or a local model (source "self")
forge learn sft  [--source teacher]     # SFT on successes, shortest first, learn.max_per_task per task
forge learn dpo                         # success vs failure of the same task version and the same prompt
```

Both write `runs/learn-<method>-<time>/` (`data.jsonl`, `adapter/`, `log_history.json`, `learn.json`);
`--merge` also saves base + adapter. `model.adapter` is merged in first, so you can keep improving an
adapter. Failures used as `rejected` are real failures (finished, out of turns or out of time), never
crashes. TRL's DPO scores whole completions, so tool output inside a multi-turn completion is part of the
log-ratio; SFT and GRPO mask it.

## Roadmap

* **Phase 2b**: periodic RFT rounds between GRPO segments inside `forge run`.
* **Phase 3**: guided replay in GRPO groups with off-policy correction, behind a flag, plus ablations
  (online only / online + replay / offline only) in the report.
