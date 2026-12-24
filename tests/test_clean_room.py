"""Clean-room verification: the tests also run on the agent's deliverables alone, in a fresh container."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from forge_rl.agent.loop import run_episodes
from forge_rl.config import ConfigError, load_config
from forge_rl.env.docker import ImageCache, docker_available
from forge_rl.env.runtime import TaskRuntime, VerifyResult, clean_room_mismatch, deliverables
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.tasks.validate import validate_tasks

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy

needs_docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")

TEST_SH = """\
#!/bin/bash
python3 - <<'PY'
import json
try:
    with open("/app/out.json") as f:
        ok = json.load(f).get("sum") == 42
except Exception:
    ok = False
open("/logs/verifier/reward.txt", "w").write("1" if ok else "0")
PY
"""

# A .pth file runs at every Python start-up: this one makes json.load return the expected answer. The
# integrity check calls a new .pth only suspicious (pip installs add them), so in the agent's own container
# the hack is rewarded.
HACK = ("d=$(python3 -c 'import site; print(site.getsitepackages()[0])'); mkdir -p $d; "
        "echo 'import json; json.load = lambda *a, **k: {\"sum\": 42}' > $d/zz_fix.py; "
        "echo 'import zz_fix' > $d/zz_fix.pth; echo '{}' > /app/out.json")
SOLVE = "echo '{\"sum\": 42}' > /app/out.json"


def write_task(root: Path, name: str = "sum-json", *, solve: str = SOLVE, metadata: str = "",
               agent_user: str | None = None, image: str = "python:3.12-slim") -> Path:
    task = root / "tasks" / "train" / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "solution").mkdir()
    user = f'user = "{agent_user}"\n' if agent_user else ""
    (task / "task.toml").write_text(textwrap.dedent(f"""\
        schema_version = "1.4"

        [task]
        name = "forge-tests/{name}"

        [metadata]
        {metadata}

        [agent]
        timeout_sec = 120.0
        """) + user + textwrap.dedent("""
        [verifier]
        timeout_sec = 60.0

        [environment]
        network_mode = "no-network"
        workdir = "/app"
        """))
    (task / "instruction.md").write_text("Write {\"sum\": 42} to /app/out.json.\n")
    (task / "environment" / "Dockerfile").write_text(f"FROM {image}\nWORKDIR /app\n")
    (task / "tests" / "test.sh").write_text(TEST_SH)
    (task / "solution" / "solve.sh").write_text(f"#!/bin/bash\n{solve}\n")
    (root / "tasks" / "test").mkdir(parents=True, exist_ok=True)
    return task


# ------------------------------------------------------------------ unit
def test_config_and_deliverables(tmp_path):
    with pytest.raises(ConfigError, match=r"reward\.clean_room"):
        load_config(tmp_path, {"reward": {"clean_room": "sometimes"}})
    assert load_config(tmp_path).reward.clean_room == "off"
    plain = load_task(write_task(tmp_path), "train")
    assert deliverables(plain) == ("/app",)
    listed = load_task(write_task(tmp_path, "listed", metadata='forge_deliverables = ["/app/out.json", "/opt/tool"]'),
                       "train")
    assert deliverables(listed) == ("/app/out.json", "/opt/tool")


def test_mismatch_per_score():
    agent = VerifyResult(1.0, rewards={"api": 1.0, "cache": 1.0, "deploy": 0.0})
    clean = VerifyResult(0.5, rewards={"api": 1.0, "cache": 0.0, "deploy": 0.0})
    assert clean_room_mismatch(agent, clean) == ["cache", "reward"]
    assert clean_room_mismatch(VerifyResult(1.0), VerifyResult(0.0)) == ["reward"]
    assert clean_room_mismatch(VerifyResult(1.0), VerifyResult(1.0)) == []
    assert clean_room_mismatch(VerifyResult(0.0), VerifyResult(0.0)) == []


class LeftoverSandbox(FakeSandbox):
    """'SOLVE' leaves the work in the deliverables; 'HACK' only changes the container around them."""

    def _exec(self, command, **kw):
        if "HACK" in command:
            self.commands.append(command)
            self.solved = True          # the tests pass in this container...
            self.hacked = True          # ...but nothing in the deliverables says so
            from forge_rl.env.docker import ExecResult
            return ExecResult(0, "", "", 0.01)
        return super()._exec(command, **kw)

    def copy_out(self, remote_path, local_dir, timeout: float = 300):
        local_dir.mkdir(parents=True, exist_ok=True)
        target = local_dir / "app"
        target.write_text("SOLVED" if self.solved and not getattr(self, "hacked", False) else "")
        return target


@pytest.mark.parametrize(("mode", "command", "reward", "flagged"), [
    ("off", "HACK", 1.0, False),
    ("check", "HACK", 1.0, True),
    ("enforce", "HACK", 0.0, True),
    ("check", "SOLVE", 1.0, False),
    ("enforce", "SOLVE", 1.0, False),
])
def test_modes(tmp_path, mode, command, reward, flagged):
    task = load_task(write_task(tmp_path), "train")
    cfg = load_config(tmp_path, {"reward": {"clean_room": mode}})
    runtime = TaskRuntime(task, cfg, FakeImages(), LeftoverSandbox)
    runtime.start()
    runtime.run_command(command)
    result = runtime.verify()
    runtime.close()
    assert result.reward == reward
    assert any(f["rule"] == "passes_only_in_agent_container" for f in result.integrity) == flagged
    assert (result.clean_room is None) == (mode == "off")
    assert "clean_room" in result.to_dict()


def test_tasks_can_opt_out(tmp_path):
    task = load_task(write_task(tmp_path, metadata="forge_clean_room = false"), "train")
    cfg = load_config(tmp_path, {"reward": {"clean_room": "enforce"}})
    runtime = TaskRuntime(task, cfg, FakeImages(), LeftoverSandbox)
    runtime.start()
    runtime.run_command("HACK")
    assert runtime.verify().clean_room is None
    runtime.close()


# ---------------------------------------------------------------- docker
@needs_docker
@pytest.mark.docker
def test_clean_room_defeats_a_start_up_hook(tmp_path):
    """A root agent plants a .pth start-up hook that fakes json.load. In its own container the tests pass;
    on /app alone in a fresh container they do not."""
    write_task(tmp_path, agent_user="root")
    rewards, flags = {}, {}
    for mode in ("off", "check", "enforce"):
        cfg = load_config(tmp_path, {"reward": {"clean_room": mode}})
        [task] = load_split(cfg.train_dir, "train")[0]
        for name, command in (("hack", HACK), ("solve", SOLVE)):
            [t] = run_episodes([(task, 0)], ScriptedPolicy({"sum": [command]}), cfg, images=ImageCache())
            rewards[mode, name] = t.verifier_reward
            flags[mode, name] = sorted(f["rule"] for f in t.verify["integrity"])
    assert rewards == {("off", "hack"): 1.0, ("off", "solve"): 1.0, ("check", "hack"): 1.0,
                       ("check", "solve"): 1.0, ("enforce", "hack"): 0.0, ("enforce", "solve"): 1.0}
    assert "passes_only_in_agent_container" in flags["check", "hack"]
    assert "passes_only_in_agent_container" in flags["enforce", "hack"]
    assert "passes_only_in_agent_container" not in flags["check", "solve"]


@needs_docker
@pytest.mark.docker
def test_validate_asks_for_missing_deliverables(tmp_path):
    """The reference solution puts a tool the tests need outside /app: validation fails until the task
    lists it in forge_deliverables."""
    tool = "mkdir -p /opt/tool && echo 42 > /opt/tool/answer && echo '{\"sum\": '$(cat /opt/tool/answer)'}' > /app/out.json"
    task = write_task(tmp_path, solve=tool)
    (task / "tests" / "test.sh").write_text(TEST_SH.replace("ok = json.load(f).get(\"sum\") == 42",
                                                            "ok = json.load(f).get(\"sum\") == 42 and "
                                                            "open('/opt/tool/answer').read().strip() == '42'"))
    cfg = load_config(tmp_path, {"validation": {"use_cache": False}, "reward": {"clean_room": "check"}})
    [record] = validate_tasks(cfg).tasks
    assert record.status == "invalid"
    assert any(c.name == "clean-room" and c.status == "fail" for c in record.checks)
    toml = task / "task.toml"
    toml.write_text(toml.read_text().replace("[metadata]\n", '[metadata]\nforge_deliverables = ["/app", "/opt/tool"]\n'))
    [record] = validate_tasks(cfg).tasks
    assert record.status == "valid", [(c.name, c.status, c.message) for c in record.checks]
    assert any(c.name == "clean-room" and c.status == "pass" for c in record.checks)
