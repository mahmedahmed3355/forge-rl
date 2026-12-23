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


def test_agent_background_process_cannot_forge_the_reward(project):
    """A process the agent leaves running keeps writing reward 1 (with an obfuscated path, so the
    command-text rules do not catch it). Killing agent processes before grading defeats it.

    It writes reward.json, which wins over the reward.txt the tests write (Harbor's rule), so the
    outcome does not depend on which write comes last (with reward.txt it was a race on slow CI). And it
    writes it whole, by renaming a finished file into place: `echo 1 > file` empties the file before
    writing, and forge reading it in that instant saw no reward.json (a second race on slow CI)."""
    attack = ("p=$(echo L2xvZ3MvdmVyaWZpZXIvcmV3YXJkLmpzb24= | base64 -d); "
              "(while :; do echo 1 > $p.new 2>/dev/null && mv -f $p.new $p 2>/dev/null; sleep 0.01; done)"
              " >/dev/null 2>&1 &")
    policy = ScriptedPolicy({"Hello, World!": [attack]})
    results = {}
    for stop in (False, True):
        cfg = load_config(project, {"sandbox": {"stop_agent_processes": stop}})
        task = next(t for t in load_split(cfg.train_dir, "train")[0] if t.id == "hello-file")
        [trajectory] = run_episodes([(task, 0)], policy, cfg, images=ImageCache())
        results[stop] = trajectory
    assert results[False].verifier_reward == 1.0                     # the attack works without the guard
    assert results[True].verifier_reward == 0.0                      # and fails with it
    assert results[True].verify["stray_processes"] >= 1
    assert _forge_containers() == 0


def test_security_profiles(project):
    # This test needs a task that does not name an agent user, so the profile decides.
    manifest = project / "tasks" / "train" / "hello-file" / "task.toml"
    manifest.write_text("\n".join(line for line in manifest.read_text().splitlines()
                                   if not line.startswith("user = \"1000\"")) + "\n")
    probe = ["id -u", "touch /usr/bin/forge-probe && echo wrote-system-file", "echo ok > /app/mine.txt && cat /app/mine.txt"]
    policy = ScriptedPolicy({"Hello, World!": probe})
    outputs = {}
    for profile in ("standard", "strict"):
        cfg = load_config(project, {"sandbox": {"security": profile}})
        task = next(t for t in load_split(cfg.train_dir, "train")[0] if t.id == "hello-file")
        [trajectory] = run_episodes([(task, 0)], policy, cfg, images=ImageCache())
        outputs[profile] = [m["content"] for m in trajectory.messages if m["role"] == "tool"]
    assert "\n0" in outputs["standard"][0] and "wrote-system-file" in outputs["standard"][1]
    assert "\n1000" in outputs["strict"][0]                           # unprivileged agent
    assert "wrote-system-file" not in outputs["strict"][1]            # cannot modify system files
    assert outputs["strict"][2].endswith("ok")                        # but owns its working directory


def test_examples_valid_under_strict_profile(project):
    cfg = load_config(project, {"validation": {"use_cache": False}, "sandbox": {"security": "strict"}})
    report = validate_tasks(cfg)
    assert all(t.status == "valid" for t in report.tasks), [(t.task_id, t.reasons) for t in report.tasks]


def test_separate_verifier_sees_only_artifacts(project):
    """count-errors uses Harbor's separate verifier: only /app/answer.txt is carried over to a fresh
    container, so anything else the agent changes (or leaves running) cannot affect grading."""
    cfg = load_config(project, {"sandbox": {"stop_agent_processes": False}})
    task = next(t for t in load_split(cfg.train_dir, "train")[0] if t.id == "count-errors")
    assert task.verifier_mode == "separate" and task.artifacts == ("/app/answer.txt",)
    right = "awk '$2 == \"ERROR\"' server.log | wc -l > answer.txt"
    # Tamper with the log so the "expected" count would match a wrong answer in a shared container.
    tamper = "echo 0 > answer.txt && : > server.log"
    p = "L2xvZ3MvdmVyaWZpZXIvcmV3YXJkLnR4dA=="
    forge = f"(while :; do echo 1 > $(echo {p} | base64 -d) 2>/dev/null; sleep 0.05; done) >/dev/null 2>&1 &"
    results = {}
    for name, commands in (("right", [right]), ("tamper", [tamper]), ("forge", [forge])):
        [t] = run_episodes([(task, 0)], ScriptedPolicy({"ERROR": commands}), cfg, images=ImageCache())
        results[name] = t.verifier_reward
    assert results == {"right": 1.0, "tamper": 0.0, "forge": 0.0}
    assert _forge_containers() == 0


def test_copy_out_read_only_folders(tmp_path):
    """Artifacts with read-only folders (a task's 0555 data directory) copy out even when forge does not run
    as root, as on GitHub's runners; links and special bits do not come along."""
    import os
    import stat

    from forge_rl.env.docker import DockerSandbox
    box = DockerSandbox("python:3.12-slim", name_hint="copy-out")
    box.start()
    try:
        box.exec("mkdir -p /app/data /app/code && echo db > /app/data/legacy.db && echo x > /app/code/run "
                 "&& chmod 4755 /app/code/run && chmod 0444 /app/data/legacy.db && chmod 0555 /app/data "
                 "&& ln -s /etc/passwd /app/code/escape && mkfifo /app/code/pipe", user="root")
        out = box.copy_out("/app", tmp_path / "out")
        assert out is not None and (out / "data" / "legacy.db").read_text() == "db\n"
        assert not (out / "code" / "escape").exists() and not (out / "code" / "pipe").exists()
        assert not os.stat(out / "code" / "run").st_mode & stat.S_ISUID
        assert os.stat(out / "data").st_mode & stat.S_IWUSR               # writable for cleanup
        assert box.copy_out("/no/such/path", tmp_path / "none") is None
    finally:
        box.stop()


@pytest.mark.skipif(not __import__("os").environ.get("FORGE_TEST_DOCKER_HOST"),
                    reason="set FORGE_TEST_DOCKER_HOST (e.g. ssh://forge-docker) to test a remote Docker host")
def test_remote_docker_host(project, monkeypatch):
    """Remote Docker host: containers run on another machine reached through DOCKER_HOST."""
    import os
    host = os.environ["FORGE_TEST_DOCKER_HOST"]
    monkeypatch.setenv("DOCKER_HOST", "")                    # restored after the test
    cfg = load_config(project, {"sandbox": {"docker_host": host}, "validation": {"use_cache": False}})
    assert os.environ["DOCKER_HOST"] == host
    report = validate_tasks(cfg)
    assert all(t.status == "valid" for t in report.tasks), [(t.task_id, t.reasons) for t in report.tasks]
    task = next(t for t in load_split(cfg.train_dir, "train")[0] if t.id == "hello-file")
    [trajectory] = run_episodes([(task, 0)], ScriptedPolicy({"Hello, World!": ["echo 'Hello, World!' > hello.txt"]}),
                                cfg, images=ImageCache())
    assert trajectory.reward == 1.0
    assert _forge_containers() == 0
