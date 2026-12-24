# Importing trajectories for the warm-up

The warm-up (SFT before GRPO) needs successful trajectories. Without a teacher model, `forge import` turns
other agents' public trajectories into forge warm-up rows, and keeps out everything that overlaps the
benchmarks you will report on.

```bash
forge import open-thoughts/OpenThoughts-Agent-v1-SFT \
    --against ../crossstack-bench/tasks --against ../ai-code-evaluation-benchmarks/tasks \
    --out data/sft.jsonl
forge run -s warmup.data=data/sft.jsonl
```

Sources are local `.jsonl` / `.json` / `.parquet` files, folders of them, or Hugging Face dataset ids
(`name` or `name:split`, with `datasets` installed). Several can be given; duplicates are dropped.

## Format: terminus-2

Supported today: **terminus-2**, the Harbor / Terminal-Bench agent. Many public terminal-agent datasets use
it (OpenThoughts-Agent, the Nemotron and LiteCoder terminal corpora, the `*-traces-terminus-2` sets). A row
has `conversations`; every assistant message is a JSON batch of `keystrokes`, and the next user message
holds the terminal output.

| terminus-2 | forge |
|---|---|
| its own system prompt and the task in the first user message | forge's system prompt, the task text |
| a batch of keystrokes | one `run_command` call, the commands one per line; analysis and plan as its content |
| "New Terminal Output: ..." | the tool result, without the shell prompt lines |
| `task_complete: true` (and the "Are you sure?" round) | the final assistant message, without a tool call |

forge runs each command in a fresh shell, terminus-2 in one tmux shell that keeps its state. A standalone
`cd` is carried into the following commands (`cd project && cat notes.txt`). A trajectory that relies on
other shell state (`export`, `source`, `alias`, `conda activate`) or sends interactive keys (C-c, a pager's
`q`, text without a newline) is dropped. The tool results have no `exit_code:` line, unlike forge's own.

## What is dropped

| reason | |
|---|---|
| `overlaps a benchmark task` | its task shares half or more of a benchmark task's word 8-grams (`--threshold`), or it holds a canary string. The report names the tasks it matched |
| `never marked complete` | unless `--allow-unfinished` |
| `more than N commands` | `--max-turns` (32) |
| `reward below x` / `no reward` | with `--min-reward x`, for datasets with a `reward`, `score`, `success` or `passed` field |
| `depends on shell state`, `interactive keystrokes`, `not JSON`, `no commands`, `duplicate` | see above |

Always pass `--against` with every benchmark you will report on, test sets included; without it nothing is
checked, and the command says so. Next to the output, `<out>.report.json` records what was read, kept and
dropped, and which models the kept trajectories came from.

The overlap check compares task texts, not solutions: it catches the same task with a different wording
around it, not a different task that happens to need the same fix. Datasets of public tasks can contain the
public benchmarks themselves (Terminal-Bench, for one): pass their folders too if you report on them.

## Training on it

`warmup.data: data/sft.jsonl` (or `-s warmup.data=...`) makes the warm-up train on these rows instead of
collecting demonstrations, and makes it run unless `warmup.enabled: false`. In an experiment file, put it in
`set:` or in one arm, to compare a warm-up from imported data with none.
