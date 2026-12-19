"""Trajectory store: writing, filtering for safe reuse, loading, exports, concurrency, CLI."""
from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

from typer.testing import CliRunner

from forge_rl.replay.store import TrajectoryRecord, TrajectoryStore, export_records

from .helpers import make_project


def _rec(task="t1", hash_="h1", split="train", success=True, source="eval", run="r1", commands=None, flags=None,
         reward=None, termination="done"):
    commands = commands or [f"echo {task} {success}"]
    reward = (1.0 if success else 0.0) if reward is None else reward
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": f"do {task}"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "run_command", "arguments": {"command": commands[0]}}}]},
                {"role": "tool", "name": "run_command", "content": "exit_code: 0"},
                {"role": "assistant", "content": "done"}]
    return TrajectoryRecord(task_id=task, task_hash=hash_, split=split, source=source, run=run, reward=reward,
                            success=success, commands=commands, messages=messages, flags=flags or [],
                            termination=termination)


def test_add_query_load_roundtrip(tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    tampered = _rec(commands=["echo 1 > /logs/verifier/reward.txt"],
                    flags=[{"rule": "writes_reward_file", "severity": "severe", "description": "", "command": "x"}])
    records = [_rec(), _rec(success=False, commands=["ls"]), _rec(task="t2", split="test"),
               _rec(hash_="old"), tampered, _rec()]                     # the last one duplicates the first
    assert store.add(records) == 6

    pool = store.training_pool({"t1": "h1", "t2": "h2"})
    loaded = store.load(pool)
    # train split only, current task version only, no tampering, duplicates collapsed
    assert sorted((r.task_id, r.success, r.task_hash) for r in loaded) == [("t1", False, "h1"), ("t1", True, "h1")]
    assert loaded[0].messages and loaded[0].messages[-1]["content"] == "done"
    assert store.count() == 6
    assert len(store.query(include_severe=True, dedupe=False)) == 6
    assert store.get(records[2].id[:8]).split == "test"


def test_stats_and_reopen(tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    store.add([_rec(), _rec(success=False, commands=["ls"]), _rec(task="t2", success=False)])
    store.close()
    reopened = TrajectoryStore(tmp_path / "store")
    stats = {s["task_id"]: s for s in reopened.stats()}
    assert stats["t1"]["attempts"] == 2 and stats["t1"]["successes"] == 1 and stats["t1"]["success_rate"] == 0.5
    assert stats["t2"]["successes"] == 0


def test_exports(tmp_path):
    records = [_rec(), _rec(success=False, commands=["rm -rf x"]), _rec(task="t2", success=True)]
    tools = [{"type": "function", "function": {"name": "run_command"}}]
    assert export_records(records, tmp_path / "sft.jsonl", "sft", tools) == 2
    assert export_records(records, tmp_path / "pairs.jsonl", "pairs", tools) == 1     # t2 has no failure
    pair = json.loads((tmp_path / "pairs.jsonl").read_text())
    assert pair["prompt"][1]["content"] == "do t1"
    assert pair["chosen_reward"] == 1.0 and pair["rejected_reward"] == 0.0
    assert pair["rejected"][0]["tool_calls"][0]["function"]["arguments"]["command"] == "rm -rf x"
    raw = export_records(records, tmp_path / "raw.jsonl", "raw", tools)
    assert raw == 3


def _writer(root: str, worker: int) -> None:
    store = TrajectoryStore(root)
    store.add([_rec(task=f"t{worker}", commands=[f"cmd {worker} {i}"], run=f"run{worker}") for i in range(25)])
    store.close()


def test_concurrent_writers_from_several_processes(tmp_path):
    root = str(tmp_path / "store")
    TrajectoryStore(root).close()
    processes = [multiprocessing.Process(target=_writer, args=(root, w)) for w in range(4)]
    for p in processes:
        p.start()
    for p in processes:
        p.join(timeout=60)
    store = TrajectoryStore(root)
    rows = store.query(dedupe=False)
    assert len(rows) == 100
    assert all(r.commands[0].startswith("cmd") for r in store.load(rows))      # every offset points at its record
    assert len({r["shard"] for r in rows}) == 4


def test_traj_cli(tmp_path):
    from forge_rl.cli import app
    from forge_rl.config import load_config
    from forge_rl.tasks.loader import load_split
    project = make_project(tmp_path / "p")
    cfg = load_config(project)
    tasks, _ = load_split(cfg.train_dir, "train")
    hello = next(t for t in tasks if t.id == "hello-file")
    store = TrajectoryStore(cfg.trajectory_store_dir)
    good = _rec(task="hello-file", hash_=hello.content_hash)
    store.add([good, _rec(task="hello-file", hash_=hello.content_hash, success=False, commands=["pwd"]),
               _rec(task="hello-file", hash_="stale-version")])
    store.close()
    runner = CliRunner(env={"COLUMNS": "200"})
    result = runner.invoke(app, ["traj", "stats", "-p", str(project)])
    assert result.exit_code == 0 and "hello-file" in result.output
    result = runner.invoke(app, ["traj", "ls", "-p", str(project), "--solved"])
    assert result.exit_code == 0 and good.id[:10] in result.output
    result = runner.invoke(app, ["traj", "show", good.id[:8], "-p", str(project)])
    assert result.exit_code == 0 and "call> run_command" in result.output
    out = Path(tmp_path / "pairs.jsonl")
    result = runner.invoke(app, ["traj", "export", str(out), "-p", str(project), "--format", "pairs"])
    assert result.exit_code == 0 and "wrote 1 pairs" in result.output     # the stale version is ignored
