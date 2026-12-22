# Architecture

```mermaid
flowchart LR
    subgraph User
        T1[tasks/train]:::data
        T2[tasks/test]:::data
        Y[forge.yaml]:::data
    end

    subgraph Pipeline["forge run (forge_rl/pipeline.py)"]
        V[validate] --> B[baseline] --> C[calibrate] --> W[warm-up SFT] --> G[GRPO] --> E[evaluate checkpoints] --> R[report]
    end

    T1 & T2 --> V
    Y --> Pipeline

    AG[agents.py<br/>Agent: prompt · tools · turns<br/>built-in or plugin]
    PL[plugins.py<br/>module:attr · entry points]

    subgraph Agent["agent/"]
        L[loop.py<br/>batched multi-turn loop]
        P[policies.py<br/>vLLM / HF / OpenAI-compatible]
        TL[tools.py<br/>sandbox + host tools]
        PA[parsing.py<br/>hermes · qwen3_coder · mistral · json]
    end

    subgraph Sandbox["env/"]
        D[docker.py<br/>container per episode<br/>security profile]
        RT[runtime.py<br/>agent phase · oracle · verifier<br/>shared or separate]
    end

    RW[reward.py<br/>one reward policy]
    TE[train/terminal_env.py<br/>TRL environment_factory]
    TRL[(TRL GRPOTrainer)]

    B & C & E --> L
    W --> L
    Y --> AG
    PL --> AG
    AG --> L
    AG --> TE
    L --> P
    P --> PA
    L --> TL
    L --> RT
    G --> TRL --> TE --> RT
    RT --> D
    L --> RW
    TE --> RW
    R --> OUT[report.html · report.md · report.json]

    classDef data fill:#eef,stroke:#88a
```

## One episode

1. `TaskRuntime.start()` builds (once) and starts the task image as a fresh container with the security
   profile, resource limits and network mode of the task.
2. The agent (`agents.py`, built-in or a plugin) builds the starting conversation and supplies the tools.
   The policy proposes tool calls; arguments are checked against each tool's signature; a sandbox tool
   becomes a shell command that the runtime runs with per-command and per-episode time limits, as the
   task's agent user; a host tool runs in the forge process.
3. When the agent stops (or runs out of turns or time), grading starts:
   * **shared verifier** (Harbor default): every process the agent left running is killed, `tests/` is
     copied to `/tests`, and `bash /tests/test.sh` runs as the verifier user.
   * **separate verifier** (`[verifier].environment_mode = "separate"`): only the task's declared
     `artifacts` are copied out, the agent's container is removed, and the tests run in a fresh container.
4. `reward.score()` turns the verifier result, optional shaping deltas and the reward-hacking flags into
   the final reward, the same way for training and evaluation.
5. The container is removed. A `finally` block, an `atexit` hook and SIGTERM handling make sure no
   container survives an interrupted run; `forge cleanup` removes leftovers of a killed process.

## Training

`train/grpo.py` hands TRL a dataset of `{prompt, task_id}` rows (prompts from the agent's
`build_messages`) and `TerminalEnv` as `environment_factory`. TRL runs the multi-turn loop with vLLM, calls
the tool methods (generated from the agent's tools, with identical schemas), masks tool-output tokens out of the loss, and calls `get_reward()`, which grades the
episode with the same runtime and reward policy as evaluation. Each rollout is logged to
`grpo/rollouts.jsonl` (reward breakdown, commands, flags, timing), and a callback writes throughput and GPU
memory to `grpo/diagnostics.jsonl`.

## Process model

GPU stages run in their own subprocess (`python -m forge_rl.stages`), so the evaluation model, the SFT
trainer and the GRPO trainer never share GPU memory. With several GPUs the train stage is started with
`accelerate launch`. Every stage writes its status to `runs/<run>/state.json`; `forge resume` skips
finished stages and GRPO resumes from its last checkpoint.

## Code layout

| layer | where | does |
|---|---|---|
| command line | `forge_rl/cli/` (`project`, `tasks`, `agent`, `runs`, `traj`) | parses options, prints; no logic |
| services | `forge_rl/services.py` | what commands share: find tasks, open runs, pick the trained model, pick the policy (endpoint, teacher, run, local) |
| library | `tasks/`, `env/`, `agent/`, `reward.py`, `eval/`, `train/`, `replay/`, `pipeline.py` | the work; usable from Python without the CLI |
| report | `report/collect.py` → `report/html.py`, `report/markdown.py` | gathers a run's data once, then only renders |

A new command goes in the CLI module of its group and calls a service or the library; anything two
commands need goes in `services.py`, which raises `ServiceError` with a message for the user.
