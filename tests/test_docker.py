"""Integration tests against a real Docker daemon (skipped when Docker is unavailable).

They run the example tasks end to end: image build, oracle, the agent loop with
real commands in real containers, and TRL's async environment interface.
"""
from __future__ import annotations

import asyncio
import subprocess

import pytest

from forge_rl.agent.loop import run_episodes
from forge_rl.config import load_config
from forge_rl.env.docker import ImageCache, docker_available
from forge_rl.tasks.loader import load_split
from forge_rl.tasks.validate import validate_tasks
from forge_rl.train.terminal_env import make_terminal_env

from .helpers import ScriptedPolicy, make_project

pytestmark = [pytest.mark.docker, pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")]


def _forge_containers() -> int:
    out = subprocess.run(["docker", "ps", "-aq", "--filter", "label=forge-rl"], capture_output=True, text=True)
    return len(out.stdout.split())


@pytest.fixture()
def project(tmp_path):
    return make_project(tmp_path)


def test_validate_examples_in_docker(project):
    cfg = load_config(project, {"validation": {"use_cache": False}})
    report = validate_tasks(cfg)
    assert {t.task_id: t.status for t in report.tasks} == {
        "hello-file": "valid", "count-errors": "valid", "fix-script": "valid",
        "word-frequency": "valid", "csv-total": "valid"}
    assert _forge_containers() == 0


def test_agent_loop_in_docker(project):
    cfg = load_config(project, {"agent": {"max_turns": 5, "command_timeout_sec": 5}, "sandbox": {"max_concurrency": 3}})
    tasks, _ = load_split(cfg.train_dir, "train")
    policy = ScriptedPolicy({
        "Hello, World!": ["pwd", "echo 'Hello, World!' > hello.txt"],                         # cwd is /app
        "ERROR": ["awk '$2 == \"ERROR\"' server.log | wc -l > answer.txt"],
        "sum.sh": ["sleep 30", "bash sum.sh; echo after"],                                      # timeout, no fix
    })
    results = {t.task_id: t for t in run_episodes([(t, 0) for t in tasks], policy, cfg, images=ImageCache())}
    assert results["hello-file"].reward == 1.0
    assert "/app" in results["hello-file"].messages[3]["content"]
    assert results["count-errors"].reward == 1.0
    fix = results["fix-script"]
    assert "timed out" in fix.messages[3]["content"]
    assert "unexpected EOF" in fix.messages[5]["content"] and fix.reward == 0.0
    assert _forge_containers() == 0


def test_partial_credit_and_terminal_env_in_docker(project, tmp_path):
    cfg = load_config(project)
    tasks, _ = load_split(cfg.train_dir, "train")
    Env = make_terminal_env({t.id: t for t in tasks}, cfg, images=ImageCache(), rollout_log=tmp_path / "log.jsonl")

    async def episode(task_id, commands):
        env = Env()
        env.reset(task_id=task_id)
        for command in commands:
            await env.run_command(command)
        return await env.get_reward()

    async def batch():
        return await asyncio.gather(
            episode("fix-script", ["printf '#!/bin/bash\\necho 1\\n' > /app/sum.sh"]),   # runs but wrong: 0.5
            episode("fix-script", ["sed -i 's/(total + n)$/(total + n))/' /app/sum.sh"]),  # real fix: 1.0
            episode("hello-file", []),                                                     # no action: 0.0
        )

    assert asyncio.run(batch()) == [0.5, 1.0, 0.0]
    assert _forge_containers() == 0
