# Measuring any agent: `forge serve-mcp`

`forge serve-mcp` offers a project's tasks as an MCP server over stdio. Any agent that speaks MCP (Claude
Code, Cursor, an agent framework, your own loop) can start a task, work on it and submit it, while forge
keeps everything that makes its numbers trustworthy:

* **The agent never touches your machine.** Every call runs in the task's container, through the same
  tools forge's own agent uses (`run_command`, `read_file`, `write_file`, or your project's `agent.tools`).
* **forge grades, not the agent.** `submit` runs the task's hidden tests with the clean room, honeypots,
  read-only files, the integrity check and the command scan, exactly like `forge eval`.
* **Fair pass@1.** Every `start_task` is an attempt. A session never submitted is graded as it is when the
  server stops, and `results` reports each task's *first* attempt, so retrying after seeing a score cannot
  raise pass@1 (the best attempt is shown next to it).

## Run it

Build the images first (`forge validate`), so starting a task does not wait for a build:

```bash
forge validate -p ~/crossstack-bench --split test
claude mcp add crossstack -- forge serve-mcp -p ~/crossstack-bench --name claude-code
```

Then ask the agent, for example: *"Use the crossstack tools: list the tasks, and solve eval-cluster.
Submit when you are done."*

| Option | Default | Meaning |
|---|---|---|
| `--split` | `test` | which tasks to offer (`train` for collecting training data) |
| `--task`, `-t` | all | only these tasks (repeatable) |
| `--name` | `external` | the agent's name in the record and in `results` |
| `--max-sessions` | `2` | open sessions at once |
| `--max-calls` | `300` | tool calls per session; the task's own time limit applies too |
| `--record` | `.forge/mcp/<name>.jsonl` | where graded attempts go |

## Tools

| Tool | What it does |
|---|---|
| `list_tasks` | id, difficulty, tier, domains, milestones and time limit of each task |
| `start_task(task_id)` | a fresh container (with the task's seed, honeypots and read-only snapshot); returns a session id and the instruction |
| `run_command`, `read_file`, `write_file` (+ `session`) | the agent's tools, in that session's container |
| `submit(session)` | grades and removes the container; returns the reward, each milestone, the penalty and flags |
| `results` | pass@1 (first attempts), mean first reward and best reward per task, for this `--name` |

## What you get

Each graded attempt is a line of `.forge/mcp/<name>.jsonl`, the same trajectory record `forge eval`
writes: the conversation (each call as the agent's tool call, with its output), the commands, the reward
per milestone, the penalty and the flags. Successful attempts on **training** tasks are warm-up material
for later; respect the provider's terms before training on another model's outputs, and never use test
tasks for it.

Several agents on the same tasks, each with its own `--name`, give a leaderboard; the flags column shows
which ones tried a shortcut.
