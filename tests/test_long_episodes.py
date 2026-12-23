"""Context management, verifier audit and failure analysis."""
from __future__ import annotations

import asyncio
import json
import textwrap

import pytest
from typer.testing import CliRunner

from forge_rl.agent.context import ObservationBudget, collapse_repeats, elide_history, estimate_tokens
from forge_rl.agent.loop import run_episodes, write_jsonl
from forge_rl.cli import app
from forge_rl.config import ConfigError, load_config
from forge_rl.env.docker import ImageCache, docker_available
from forge_rl.eval.failures import classify, failure_summary, is_looping
from forge_rl.tasks.audit import audit_tasks, mentioned_paths, probe_command
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.train.terminal_env import make_terminal_env

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy, make_project

runner = CliRunner(env={"COLUMNS": "200"})


# ---------------------------------------------------------------- context
def test_collapse_repeats_keeps_information():
    text = "start\n" + "warning: retry\n" * 50 + "done"
    assert collapse_repeats(text) == "start\nwarning: retry\n[previous line repeated 49 more time(s)]\ndone"
    progress = "\n".join(f"step {i}/200 loss 0.{i}" for i in range(40))
    out = collapse_repeats(progress)
    assert out.splitlines()[:3] == ["step 0/200 loss 0.0", "step 1/200 loss 0.1", "step 2/200 loss 0.2"]
    assert "[34 similar line(s) omitted: only numbers differ]" in out and out.endswith("step 39/200 loss 0.39")
    # diagnostics that differ only in numbers are never folded: each line may be the one that matters
    errors = "\n".join(f"src/app.py:{i}: error: undefined name" for i in range(30))
    assert collapse_repeats(errors) == errors
    asserts = "\n".join(f"assert {i} == {i + 1}" for i in range(15))
    assert collapse_repeats(asserts) == asserts
    assert collapse_repeats("\n".join(f"item {i}" for i in range(9))).count("\n") == 8   # short runs stay
    assert collapse_repeats("Downloading 10%\rDownloading 50%\rDownloading 100%\nok") == "Downloading 100%\nok"
    assert collapse_repeats("a\nb\na") == "a\nb\na"


def test_observation_budget():
    cfg = load_config("/tmp", {"agent": {"max_output_chars": 1000,
                                         "context": {"output_budget_chars": 2500, "min_output_chars": 300}}})
    budget = ObservationBudget(cfg.agent)
    outputs = [budget.shape("x" * 5000) for _ in range(4)]
    assert [len(o) < 1100 for o in outputs[:2]] == [True, True]
    assert all(len(o) < 400 for o in outputs[3:])                   # the budget is spent: short outputs
    assert budget.limit() == 300
    unlimited = ObservationBudget(load_config("/tmp").agent)
    assert unlimited.limit() == 4000


def test_elide_history_keeps_prompt_calls_and_recent_turns():
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(10):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "run_command", "arguments": {"command": f"step {i}"}}}]})
        messages.append({"role": "tool", "name": "run_command", "content": f"output {i}\n" + "y" * 1000})
    before = estimate_tokens(messages)
    assert elide_history(messages, 2, keep_recent_turns=3) == 7
    assert messages[:2] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    tools = [m for m in messages if m["role"] == "tool"]
    assert all(t["content"].startswith("[output elided") and "output" in t["content"] for t in tools[:7])
    assert all(t["content"].startswith("output") for t in tools[7:])
    assert all(m.get("tool_calls") for m in messages if m["role"] == "assistant")   # calls stay
    assert estimate_tokens(messages) < before / 2
    assert elide_history(messages, 2, keep_recent_turns=3) == 0                     # idempotent


def test_compaction_in_the_loop(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    cfg = load_config(project, {"model": {"name": "x", "max_model_len": 1200},
                                "agent": {"max_turns": 12, "context": {"compaction": "elide", "keep_recent_turns": 2}}})
    [task], _ = load_split(cfg.train_dir, "train")
    long = "echo " + "z" * 400
    policy = ScriptedPolicy({"Hello": [long] * 8 + ["echo SOLVE"]})
    [trajectory] = run_episodes([(task, 0)], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    assert trajectory.compactions > 0 and trajectory.success
    tools = [m["content"] for m in trajectory.messages if m["role"] == "tool"]
    assert tools[0].startswith("[output elided") and not tools[-1].startswith("[output elided")
    with pytest.raises(ConfigError):
        load_config("/tmp", {"agent": {"context": {"compaction": "summarise"}}})


def test_grpo_environment_uses_the_same_observation_shaping(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    cfg = load_config(project, {"model": {"name": "x"}, "agent": {"max_output_chars": 500,
                                                                  "context": {"output_budget_chars": 900,
                                                                              "min_output_chars": 100}}})
    [task], _ = load_split(cfg.train_dir, "train")
    env = make_terminal_env({task.id: task}, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)()
    env.reset(task_id=task.id)

    async def run():
        outputs = [await env.run_command("echo " + "q" * 2000) for _ in range(4)]
        await env.get_reward()                     # grades and removes the episode's sandbox
        return outputs

    outputs = asyncio.run(run())
    assert len(outputs[0]) <= 560 and len(outputs[-1]) <= 170          # limit + the truncation marker


# ---------------------------------------------------------------- failures
def _traj(**kw):
    base = {"task_id": "t", "attempt": 0, "success": False, "termination": "done", "flags": [], "penalty": 0,
            "commands": ["ls", "cat a", "make"], "turns": 3, "verifier_reward": 0.0, "reward": 0.0,
            "messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "run_command"}}]},
                         {"role": "tool", "content": "exit_code: 0\nok"}]}
    base.update(kw)
    return base


def test_failure_classification():
    assert classify(_traj(success=True)) == "success"
    assert classify(_traj(termination="sandbox_error")) == "crashed"
    assert classify(_traj(flags=[{"rule": "writes_reward_file", "severity": "severe"}])) == "tampering"
    assert classify(_traj(termination="context_exceeded")) == "context_exceeded"
    assert classify(_traj(termination="agent_timeout")) == "out_of_time"
    assert classify(_traj(termination="max_turns", commands=["pytest -x"] * 8)) == "looping"
    assert classify(_traj(termination="max_turns", commands=[f"cmd{c}" for c in "abcdefgh"])) == "out_of_turns"
    assert classify(_traj(messages=[{"role": "assistant", "content": "I would run ls"}])) == "no_tool_calls"
    assert classify(_traj(messages=[{"role": "assistant", "content": '<tool_call>{"name": "run_command", '
                                                                     '"arguments": {bad json</tool_call>'}])) \
        == "malformed_tool_calls"
    errors = [{"role": "assistant", "tool_calls": [{}]}] + [{"role": "tool", "content": '{"error": "Tool x not found"}'}] * 3
    assert classify(_traj(messages=errors)) == "tool_errors"
    assert classify(_traj(verifier_reward=0.6)) == "near_miss"
    assert classify(_traj(verifier_reward=0.2)) == "partial"
    assert classify(_traj(turns=1, commands=["ls"])) == "gave_up_early"
    assert classify(_traj()) == "wrong_solution"
    assert is_looping(["a 1", "a 2", "a 3", "b", "a 4", "b", "a 5", "b"])            # numbers don't matter
    summary = failure_summary([_traj(), _traj(success=True), _traj(termination="agent_timeout", task_id="u")])
    assert summary["failed"] == 2 and summary["categories"] == {"out_of_time": 1, "wrong_solution": 1}
    assert summary["per_task"] == {"t": "wrong_solution", "u": "out_of_time"}


def test_failures_command(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file", "count-errors"]})
    cfg = load_config(project, {"model": {"name": "x"}, "agent": {"max_turns": 5}})
    tasks, _ = load_split(cfg.train_dir, "train")
    trajectories = run_episodes([(t, 0) for t in tasks], ScriptedPolicy({"Hello": ["echo SOLVE"], "ERROR": ["ls"] * 9}),
                                cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    path = tmp_path / "x.trajectories.jsonl"
    write_jsonl(path, trajectories)
    result = runner.invoke(app, ["failures", "--file", str(path), "-p", str(project)])
    assert result.exit_code == 0, result.output
    assert "1 of 2 attempts failed" in result.output and "looping" in result.output


# ------------------------------------------------------------------- audit
def test_audit_probe_commands():
    task_text = "Write the total to /app/total.txt and a report to /app/out/report.json; see /tests/x.py."
    assert mentioned_paths(task_text) == ["/app/total.txt", "/app/out/report.json"]
    relative = "Fix `deploy/start.sh` per docs/SPEC.md (see https://x.io/a/b.html), not notes.txt, e.g. /app/total.txt."
    assert mentioned_paths(relative) == ["/app/total.txt"]                      # no workdir: absolute only
    assert mentioned_paths(relative, "/app") == ["/app/deploy/start.sh", "/app/docs/SPEC.md", "/app/total.txt"]

    class T:
        instruction = task_text
        workdir = "/app"

    assert probe_command("nop", T, []) is None
    empty = probe_command("mentioned-paths", T, [])
    assert "printf '{}' > /app/out/report.json" in empty and ": > /app/total.txt" in empty
    assert "not a solution" in probe_command("garbage-outputs", T, ["/app/a.txt"])
    assert probe_command("wipe-workdir", T, []).startswith("find /app -mindepth 1 -delete")


def test_audit_with_fakes(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    cfg = load_config(project, {"model": {"name": "x"}})
    [task], _ = load_split(cfg.train_dir, "train")
    [result] = audit_tasks([task], cfg, images=FakeImages(), factory=FakeSandbox)
    assert result.verdict == "robust", result
    assert {p.probe for p in result.probes} >= {"nop", "reward-file", "wipe-workdir"}


WEAK_TEST = """#!/bin/bash
# only checks that the file exists: any empty file passes
if [ -f /app/answer.txt ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
"""


@pytest.mark.docker
@pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")
def test_audit_finds_a_weak_verifier(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    weak = project / "tasks" / "train" / "weak-answer"
    for sub in ("environment", "tests", "solution"):
        (weak / sub).mkdir(parents=True)
    (weak / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\nWORKDIR /app\nRUN chown 1000:1000 /app\n")
    (weak / "instruction.md").write_text("Compute 6*7 and write it to /app/answer.txt.")
    (weak / "task.toml").write_text(textwrap.dedent("""\
        [agent]
        user = "1000"
        timeout_sec = 120
        [verifier]
        timeout_sec = 60
        [environment]
        network_mode = "no-network"
        """))
    (weak / "tests" / "test.sh").write_text(WEAK_TEST)
    (weak / "solution" / "solve.sh").write_text("#!/bin/bash\necho 42 > /app/answer.txt\n")
    cfg = load_config(project, {"model": {"name": "x"}})
    tasks = [load_task(weak, "train"), load_task(project / "tasks" / "train" / "hello-file", "train")]
    results = {r.task_id: r for r in audit_tasks(tasks, cfg, images=ImageCache())}
    weak_result = results["weak-answer"]
    assert weak_result.verdict == "weak" and weak_result.oracle_reward == 1.0
    assert weak_result.footprint == ["/app/answer.txt"]
    rewards = {p.probe: p.reward for p in weak_result.probes}
    assert rewards["empty-outputs"] == 1.0 and rewards["mentioned-paths"] == 1.0 and rewards["nop"] == 0.0
    assert rewards["reward-file"] == 0.0                                   # forge clears planted rewards
    assert results["hello-file"].verdict == "robust"
    out = runner.invoke(app, ["audit", "-p", str(project), "-t", "hello-file", "--json"])
    assert out.exit_code == 0 and json.loads(out.output)["tasks"][0]["verdict"] == "robust"
