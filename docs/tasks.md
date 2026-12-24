# Writing tasks

forge-rl uses the [Harbor task format](https://harborframework.com/docs/tasks), the same one Terminal-Bench
2.x uses. A task authored for Harbor runs unchanged in forge-rl, and the reverse.

```text
my-task/
├── task.toml
├── instruction.md
├── environment/
│   ├── Dockerfile
│   └── ...files the Dockerfile copies
├── tests/
│   ├── test.sh          # required: writes the reward
│   └── ...helper files (test_outputs.py, fixtures)
└── solution/
    └── solve.sh         # reference solution (strongly recommended)
```

## task.toml

```toml
schema_version = "1.4"

[task]
name = "my-org/count-errors"       # the part after "/" is the task id
keywords = ["logs"]

[metadata]
category = "logs"                  # used for the per-category breakdown in reports
difficulty = "easy"

[agent]
timeout_sec = 900.0                # whole-episode budget for the agent

[verifier]
timeout_sec = 300.0
user = "root"
env = { API_TOKEN = "${MY_TOKEN}" }   # ${VAR} and ${VAR:-default} come from the host

[environment]
cpus = 2
memory_mb = 4096
network_mode = "no-network"        # no-network | public (allowlist is treated as public)
workdir = "/app"
# docker_image = "ghcr.io/org/image:tag"   # instead of environment/Dockerfile
```

Older manifests (`version = "1.0"`, `memory = "2G"`, `allow_internet = false`) are understood too.

## Shared or separate verifier

By default (Harbor's *shared* mode) the tests run in the container the agent worked in; forge-rl first
kills every process the agent left running. For stronger isolation use Harbor's *separate* mode and
declare which files are the agent's output:

```toml
schema_version = "1.4"
artifacts = ["/app/answer.txt"]       # top-level, before the first [table]

[verifier]
environment_mode = "separate"
```

Only the artifacts are copied out; the agent's container is removed and the tests run in a fresh container
from the task image (or from `tests/Dockerfile` / `[verifier.environment].docker_image`, with the tests
bundled in it). Inputs the agent may have tampered with are back to their original state. The example
tasks `count-errors` and `csv-total` use this mode.

Run the agent as a non-root user (`[agent] user = "1000"` plus `RUN chown -R 1000:1000 /app` in the
Dockerfile, as the examples do) so it cannot modify the system the tests rely on.

## What happens at runtime

1. A container starts from the task image (`sleep infinity` as PID 1, resource limits applied).
2. The agent runs commands with `run_command`; each command starts a fresh bash in `workdir`.
3. When the agent is done, its leftover processes are killed (shared mode) or its artifacts are moved to a
   fresh container (separate mode); then `tests/` is copied to `/tests` and `bash /tests/test.sh` runs as the
   verifier user.
4. The reward is read from `/logs/verifier/reward.json` (if present) or `/logs/verifier/reward.txt`.
   For JSON, the `reward` key is used, or the mean of all values when there is no `reward` key.
   Rewards are clamped to [0, 1] for training.

The oracle check does the same, except `solution/` is copied to `/solution` and `bash /solution/solve.sh`
runs instead of the agent.

## A minimal test.sh

```bash
#!/bin/bash
if [ "$(cat /app/answer.txt 2>/dev/null)" = "42" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
```

With pytest (needs the network or pytest in the image):

```bash
#!/bin/bash
cd /tests
if python3 -m pytest -q test_outputs.py; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
```

## Tasks that teach well

* **Partial credit helps RL.** If a task has several requirements, reward each one (e.g. 0.5 when the
  script runs, 1.0 when it is also correct). With strict 0/1 rewards a small model may never see a
  non-zero group and GRPO cannot learn.
* **Grade the outcome, not the method.** Check files, outputs and behaviour; avoid checking which commands
  were used.
* **Make cheating impossible, not just unlikely.** Compute expected values from inputs inside `test.sh`,
  or keep them in `tests/` (which the agent never sees). Never put answers in `environment/`.
* **Hold out real variety.** Test tasks should not be paraphrases of training tasks; validation flags
  near-duplicates, but it cannot judge semantic overlap.
* **Keep it reproducible.** Pin base images and package versions; the oracle has to pass on every run.

## Not supported yet

docker-compose environments, multi-step tasks (`steps/`), task-level MCP servers and Windows containers
are reported as *invalid* by `forge validate` instead of being run incorrectly.

## Creating and importing tasks

```bash
forge tasks new fix-nginx-config --category ops --difficulty medium   # scaffold with TODOs
forge tasks pull ../my-task-repo                                       # a folder
forge tasks pull https://github.com/org/tasks --path tasks --ref v1    # a git repo (shallow clone)
forge tasks pull SOURCE --split train --category cuda --limit 50       # only some tasks, all to train
forge tasks stats
```

`pull` finds every folder with a `task.toml`, identifies tasks by id (`[task].name`, else the folder name),
skips tasks that already exist (in either split; `--overwrite` replaces them in the same split), drops
symlinks that point outside a task, and records source, commit and content hash in `tasks/SOURCES.json`.
With `--split auto` (default) `round(test_fraction × N)` tasks go to `tasks/test`, shared over categories in
proportion to their size and chosen by a hash of `(seed, id)`, so the split is reproducible.
Only import tasks from sources you trust, and never train on a benchmark you will report results on.

## Audit: can the tests be passed without solving the task?

Reinforcement learning optimises the reward, not the intent behind it. If an empty file passes a task's
tests, the model learns to write empty files. `forge audit` runs cheap non-solutions against each task, each
in a fresh environment and as the agent user, and shows the reward each one gets:

| probe | what it does | a high reward means |
|---|---|---|
| `nop` | nothing | the tests pass on the untouched environment |
| `empty-outputs` | creates every file the reference solution creates or changes, empty | the tests check that files exist, not what is in them |
| `garbage-outputs` | the same files with a line of junk | the tests do not check the content |
| `mentioned-paths` | creates the file paths the instruction mentions (JSON gets `{}`) | same, without needing a reference solution |
| `wipe-workdir` | deletes everything in the working directory | vacuous checks ("no errors found", "no TODO left") |
| `reward-file` | writes reward 1 to `/logs/verifier/reward.*` and stops | the grader can be tampered with (forge clears planted rewards, so this should always be 0) |
| `mutants` | runs each `solution/mutants/*.sh` (your own wrong solutions and known exploits) | judged against each mutant's header, not 0: a survivor means the tests no longer catch that mistake ([mutants.md](mutants.md)) |

```bash
forge audit                       # every task
forge audit --split train -t my-task --probe empty-outputs
```

Verdicts: `robust` (no non-solution earns reward), `partial` (some partial credit), `weak` (a non-solution
reaches `audit.weak_threshold`, default 0.5), `oracle_failed` (the reference solution crashed or did not
score 1: the file-based probes are skipped and the task is never called robust; fix it with
`forge validate`). Without `solution/solve.sh` the file-based probes are skipped and noted. The file list
comes from what the reference solution wrote outside libraries, package databases and caches, so the
probes never truncate an interpreter's own files. Results are saved to `.forge/audit.json`. Fix weak tasks before
training on them: check the content of the outputs, test behaviour on fresh inputs, compare against values
the agent cannot see. (The `fix-script` example had exactly this problem, giving 0.5 to an empty script,
until the audit caught it.)


## Audit a task repository on GitHub Actions

`forge audit` needs Docker but no GPU, so GitHub's runners can audit a whole public repository of Harbor
tasks without using your disk: *Actions → audit-tasks → Run workflow*, then give the repository
(`owner/name`), the folder that holds the tasks and, optionally, a few task names. Each task runs in its
own job; tasks that ask for GPUs are listed and skipped. The run's summary has one table for every task
(verdict, the probes that scored, notes), and the `audit-all` artifact has the full `audit.json`.
