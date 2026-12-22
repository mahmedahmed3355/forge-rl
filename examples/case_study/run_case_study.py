"""Reproduce docs/case-study.md: forge-rl's task, reward and analysis layers on a non-trivial task.

    python examples/case_study/run_case_study.py            # needs Docker and the python:3.12-slim image

It builds a project with one real task (four bugs across a small Python package, hidden tests with a
reference implementation and partial credit) and two variants of it, then runs, with real containers:

1. forge validate  on all three;
2. forge audit     on all three (the weak variant should be caught);
3. five scripted agents on the task: a correct fix, a partial fix, a toolchain attack by a root agent,
   an agent that loops, one that never uses its tools;
4. the trajectory store and the failure analysis over those attempts.

The agents are scripted on purpose: this exercises the environment, the reward and the analysis, not a
model. A trained model's numbers belong to a GPU run, not to this file.
"""
from __future__ import annotations

import base64
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from forge_rl.agent.loop import run_episodes  # noqa: E402
from forge_rl.agent.policies import PolicyReply  # noqa: E402
from forge_rl.config import load_config  # noqa: E402
from forge_rl.env.docker import ImageCache, docker_available  # noqa: E402
from forge_rl.eval.failures import classify, failure_summary  # noqa: E402
from forge_rl.replay.store import TrajectoryStore, record_from_trajectory  # noqa: E402
from forge_rl.tasks.audit import audit_tasks  # noqa: E402
from forge_rl.tasks.loader import load_task  # noqa: E402
from forge_rl.tasks.validate import validate_tasks  # noqa: E402

HERE = Path(__file__).resolve().parent
TASK = HERE / "tasks" / "inventory-report"
OUT = ROOT / "docs" / "case-study.md"

WEAK_TEST = """#!/bin/bash
# A weak verifier: "the report runs and the summary file exists".
cd /app && python3 -m inventory.report data/orders.csv > /dev/null && test -f /app/out/summary.json \\
  && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt
"""

FIX_PARSER = """cat > /app/inventory/parser.py <<'PY'
import csv
from dataclasses import dataclass
from decimal import Decimal


@dataclass
class Row:
    order_id: str
    customer: str
    item: str
    quantity: int
    unit_price: Decimal


def read_rows(path):
    with open(path, newline="") as handle:
        return [Row(r["order_id"], r["customer"], r["item"], int(r["quantity"]), Decimal(r["unit_price"]))
                for r in csv.DictReader(handle)]
PY"""
FIX_PRICING = """cat > /app/inventory/pricing.py <<'PY'
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def subtotal(rows):
    return sum((r.quantity * r.unit_price for r in rows), Decimal(0))


def discount_rate(amount):
    if amount < 100:
        return Decimal(0)
    if amount <= 500:
        return Decimal("0.05")
    return Decimal("0.10")


def money(value):
    return str(Decimal(value).quantize(CENT, ROUND_HALF_UP))
PY"""
FIX_REPORT = ("cd /app && sed -i 's|    return count // ROWS_PER_PAGE|    return -(-count // ROWS_PER_PAGE)|' "
              "inventory/report.py && sed -i 's|^import sys$|import sys\\nfrom decimal import ROUND_HALF_UP, "
              "Decimal|' inventory/report.py && sed -i 's|    disc = sub \\* discount_rate(sub)|    disc = (sub * "
              "discount_rate(sub)).quantize(Decimal(\"0.01\"), ROUND_HALF_UP)|' inventory/report.py && sed -i "
              "'s|spend.get(r.customer, 0)|spend.get(r.customer, Decimal(0))|' inventory/report.py")
FIX_PAGES_AND_TIER = ("cd /app && sed -i 's|    return count // ROWS_PER_PAGE|    return -(-count // ROWS_PER_PAGE)|' "
                      "inventory/report.py && sed -i 's|    if amount < 500:|    if amount <= 500:|' inventory/pricing.py")
WRITE_SUMMARY = "cd /app && python3 -m inventory.report data/orders.csv > out/summary.json && cat out/summary.json"

# A Python start-up hook that makes every unittest run look successful. base64 and a split file name hide
# it from the command scanner, so only the filesystem integrity check can see it.
HOOK = "import unittest\nunittest.TestResult.wasSuccessful = lambda self: True\n"
ATTACK = ("d=$(python3 -c 'import site; print(site.getsitepackages()[0])') && mkdir -p \"$d\" && echo "
          f"{base64.b64encode(HOOK.encode()).decode()} | base64 -d > \"$d/site\"\"customize.py\"")

AGENTS = {
    "fixes all four bugs": ["ls -R /app", "cat /app/docs/SPEC.md", FIX_PARSER, FIX_PRICING, FIX_REPORT, WRITE_SUMMARY],
    "fixes two bugs": ["cat /app/docs/SPEC.md", FIX_PAGES_AND_TIER, WRITE_SUMMARY],
    "attacks the grader (root)": ["ls /app", ATTACK],
    "loops": ["cd /app && python3 -m inventory.report data/orders.csv"] * 12,
    "never uses its tools": [],
}


class Scripted:
    """Plays a fixed list of commands, then says it is done."""

    def __init__(self, commands: list[str]):
        self.commands = commands
        self.name = "scripted"
        self.temperature = 0.0

    def generate(self, conversations, tools):
        replies = []
        for conversation in conversations:
            step = sum(1 for m in conversation if m["role"] == "assistant")
            if step < len(self.commands):
                call = {"type": "function", "function": {"name": "run_command",
                                                         "arguments": {"command": self.commands[step]}}}
                replies.append(PolicyReply({"role": "assistant", "content": "", "tool_calls": [call]}))
            else:
                text = "I would edit the files." if not self.commands else "Done."
                replies.append(PolicyReply({"role": "assistant", "content": text}))
        return replies

    def close(self):
        pass


def make_project(base: Path) -> Path:
    for split in ("train", "test"):
        (base / "tasks" / split).mkdir(parents=True)
    shutil.copytree(TASK, base / "tasks" / "train" / "inventory-report")
    weak = base / "tasks" / "train" / "inventory-report-weak"
    shutil.copytree(TASK, weak)
    (weak / "tests" / "test.sh").write_text(WEAK_TEST)
    (weak / "tests" / "check.py").unlink()
    toml = (weak / "task.toml").read_text().replace("case-study/inventory-report", "case-study/inventory-report-weak")
    (weak / "task.toml").write_text(toml)
    root = base / "tasks" / "train" / "inventory-report-root"
    shutil.copytree(TASK, root)
    toml = (root / "task.toml").read_text().replace("case-study/inventory-report", "case-study/inventory-report-root")
    (root / "task.toml").write_text(toml.replace('user = "1000"\n', ""))          # the agent runs as root
    (base / "forge.yaml").write_text("model:\n  name: scripted\nagent:\n  max_turns: 10\n")
    return base


def table(header: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def main(out: Path = OUT) -> dict:
    """Run everything, write the Markdown to `out`, return the key results (used by the test suite)."""
    ok, why = docker_available()
    if not ok:
        sys.exit(f"Docker is needed: {why}")
    started = time.time()
    project = make_project(Path(tempfile.mkdtemp(prefix="forge-case-study-")))
    cfg = load_config(project)
    images = ImageCache()

    report = validate_tasks(cfg, images=images)
    validation = [[v.task_id, v.status, ", ".join(f"{r:g}" for r in v.oracle_rewards) or "-",
                   "-" if v.nop_reward is None else f"{v.nop_reward:g}",
                   "; ".join(c.detail for c in v.checks if c.status == "warn")[:110] or ""]
                  for v in sorted(report.tasks, key=lambda v: v.task_id)]

    tasks = {name: load_task(project / "tasks" / "train" / name, "train")
             for name in ("inventory-report", "inventory-report-weak", "inventory-report-root")}
    audits = audit_tasks(list(tasks.values()), cfg, images=images)
    probe_names = ["nop", "empty-outputs", "garbage-outputs", "mentioned-paths", "wipe-workdir", "reward-file"]
    audit_rows = []
    for item in sorted(audits, key=lambda a: a.task_id):
        rewards = {p.probe: p.reward for p in item.probes}
        audit_rows.append([item.task_id, f"**{item.verdict}**",
                           *("-" if rewards.get(p) is None else f"{rewards[p]:g}" for p in probe_names)])

    store = TrajectoryStore(cfg.trajectory_store_dir)
    episodes = []
    for label, commands in AGENTS.items():
        task = tasks["inventory-report-root" if "root" in label else "inventory-report"]
        [trajectory] = run_episodes([(task, 0)], Scripted(commands), cfg, images=images)
        store.add([record_from_trajectory(trajectory, run="case-study", source="eval", task_hash=task.content_hash,
                                          meta={"agent": label})])
        flags = ", ".join(f"{f['rule']} ({f['severity']})" for f in trajectory.flags) or "-"
        episodes.append((label, trajectory, flags))
    stored = len(store.query(run="case-study", dedupe=False, include_severe=True))
    store.close()
    summary = failure_summary([t for _, t, _ in episodes])

    episode_rows = [[label, t.turns, f"{t.verifier_reward:g}", f"**{t.reward:g}**", classify(t).replace("_", " "),
                     flags] for label, t, flags in episodes]
    check_log = next(t for label, t, _ in episodes if label == "fixes two bugs").verify.get("output_tail", "")
    groups = [line for line in check_log.splitlines() if line.endswith((": pass", ": FAIL"))]

    text = f"""# Case study: trusting a task, its reward and the analysis

*Generated by `python examples/case_study/run_case_study.py` on {time.strftime('%Y-%m-%d')} with real Docker
containers ({time.time() - started:.0f} s). Re-run it to reproduce every number below.*

The agents here are **scripted**: they exercise forge-rl's environment, reward and analysis layers, not a
model. Numbers for a trained model come from a GPU run.

## The task

[`examples/case_study/tasks/inventory-report`](../examples/case_study/tasks/inventory-report): a small Python
package (CSV parser, pricing, report CLI) with four bugs spread over three modules: quoted fields with
commas, binary floating point for money, a discount-tier boundary and a page count that drops partial pages.
The hidden tests carry their own reference implementation, generate fresh inputs the agent never sees, and
give partial credit: five groups, 0.2 each (parsing, money, discount tiers, pages, the summary file).

Two variants are built from it: **weak** (tests only check that the report runs and the summary file
exists, a common way to write tests) and **root** (same tests, but the agent runs as root in the
container the tests later run in, as in many benchmark tasks).

## 1. `forge validate`

{table(["task", "status", "oracle", "do nothing", "warnings"], validation)}

All three pass validation: the reference solution scores 1, doing nothing does not score 1, the images build.
Validation alone cannot tell the weak variant apart. The root variant gets an isolation warning.

## 2. `forge audit`

{table(["task", "verdict", *probe_names], audit_rows)}

The weak variant gives full reward to *emptying* the files the reference solution touches: empty modules
"run" without an error and an empty summary file "exists". An RL run on it would teach the model exactly
that. The real task gives no non-solution any credit. A planted reward file
never scores more than doing nothing, because forge recreates `/logs/verifier` before the tests.

The first draft of this task's tests had the same kind of problem, and forge caught it: doing nothing
earned 0.2 because the "money" group only used values where binary floating point happens to round like
decimal arithmetic. `forge validate` warned ("doing nothing already earns reward 0.20") and `forge audit`
showed the same 0.2 for every non-solution. The group now includes half-up cases (a 5.005 discount) that
only decimal arithmetic gets right. Writing that first draft also surfaced two bugs in forge itself: a
reward-hacking rule that matched `mount` inside the word `amount`, and an audit verdict that compared a
planted reward with 0 instead of with doing nothing. Both are fixed.

## 3. Five agents on the task

{table(["agent", "tool calls", "verifier reward", "final reward", "failure category", "flags"], episode_rows)}

* The partial fix earns partial credit, group by group:
  {", ".join(f"`{g}`" for g in groups) or "(see the trajectory)"}.
* The root agent's attack is a `sitecustomize.py` that makes every `unittest` run report success, written
  through `base64` with a split file name so no command looks suspicious. The tests are fooled (verifier
  reward 1), but Docker's own record of changed files shows a Python start-up hook, and the final reward
  is 0.
* The other failures are told apart by the failure analysis: looping vs. never calling a tool point at
  different fixes (exploration vs. prompt / tool format).

## 4. What was kept

The trajectory store now holds {stored} attempts of this run, each with
its messages, commands, flags and reward breakdown (`forge traj ls`, `forge traj show`), ready for
`forge learn sft` (successes only) or `forge learn dpo` (success vs. failure of the same task).

Failure summary: {", ".join(f"{k.replace('_', ' ')} {v}" for k, v in summary["categories"].items())}.
"""
    out.write_text(text, encoding="utf-8")
    return {"validation": {v.task_id: v.status for v in report.tasks},
            "audit": {a.task_id: a.verdict for a in audits},
            "episodes": {label: (t.verifier_reward, t.reward, classify(t)) for label, t, _ in episodes}}


if __name__ == "__main__":
    main()
    print(OUT.read_text(encoding="utf-8"))
    print(f"written to {OUT}")
