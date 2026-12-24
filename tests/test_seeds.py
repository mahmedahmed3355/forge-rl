"""Seeded episodes: a task makes its data from FORGE_SEED when the episode starts; the tests get the same seed."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from forge_rl.agent.loop import run_episodes
from forge_rl.config import load_config
from forge_rl.env.docker import ExecResult, ImageCache, SandboxError, docker_available
from forge_rl.env.runtime import TaskRuntime
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.tasks.validate import milestone_checks, validate_tasks
from forge_rl.tasks.variants import SEEDED_STEPS, make_variants

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy

needs_docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")

GEN = """\
import os, random, sys
rng = random.Random(int(os.environ["FORGE_SEED"]))
numbers = [rng.randint(1, 1000) for _ in range(rng.randint(20, 40))]
if len(sys.argv) > 1:
    print(sum(numbers) if sys.argv[1] == "sum" else max(numbers))
else:
    open("/app/numbers.txt", "w").write("\\n".join(map(str, numbers)) + "\\n")
"""

TEST_SH = """\
#!/bin/bash
sum=$(python3 /tests/gen.py sum); max=$(python3 /tests/gen.py max)
s=0; m=0
[ "$(tr -d '[:space:]' < /app/sum.txt 2>/dev/null)" = "$sum" ] && s=1
[ "$(tr -d '[:space:]' < /app/max.txt 2>/dev/null)" = "$max" ] && m=1
echo "{\\"sum\\": $s, \\"max\\": $m}" > /logs/verifier/reward.json
"""

SUM = "python3 -c \"print(sum(int(x) for x in open('/app/numbers.txt')))\" > /app/sum.txt"
MAX = "python3 -c \"print(max(int(x) for x in open('/app/numbers.txt')))\" > /app/max.txt"


def write_task(root: Path, name: str = "seeded-sum", *, seeded: bool = True) -> Path:
    task = root / "tasks" / "train" / name
    for folder in ("environment", "tests", "solution/steps"):
        (task / folder).mkdir(parents=True)
    seed = 'forge_seed_command = "python3 /opt/gen.py"\n' if seeded else ""
    (task / "task.toml").write_text(textwrap.dedent("""\
        schema_version = "1.4"

        [task]
        name = "forge-tests/{name}"

        [metadata]
        forge_milestones = ["sum", "max"]
        """).replace("{name}", name) + seed + textwrap.dedent("""
        [agent]
        user = "1000"
        timeout_sec = 120.0

        [verifier]
        timeout_sec = 60.0

        [environment]
        network_mode = "no-network"
        workdir = "/app"
        """))
    (task / "instruction.md").write_text("Write the sum of /app/numbers.txt to /app/sum.txt and their max to "
                                         "/app/max.txt.\n")
    (task / "environment" / "gen.py").write_text(GEN)
    (task / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim\nCOPY gen.py /opt/gen.py\nWORKDIR /app\n"
        "RUN chown 1000:1000 /app\n")
    (task / "tests" / "gen.py").write_text(GEN)
    (task / "tests" / "test.sh").write_text(TEST_SH)
    (task / "solution" / "steps" / "01-sum.sh").write_text(f"#!/bin/bash\nset -e\n{SUM}\n")
    (task / "solution" / "steps" / "02-max.sh").write_text(f"#!/bin/bash\nset -e\n{MAX}\n")
    (task / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\nfor s in "$(dirname "$0")"/steps/*.sh; do bash "$s"; done\n')
    (root / "tasks" / "test").mkdir(parents=True, exist_ok=True)
    return task


# ------------------------------------------------------------------ unit
class SeedSandbox(FakeSandbox):
    def __init__(self, task, image, cfg):
        super().__init__(task, image, cfg)
        self.calls: list[tuple[str, str | None, dict | None]] = []

    def exec(self, command, timeout=120, user=None, env=None, workdir=None):
        self.calls.append((command, user, env))
        if "fail-setup" in command:
            return ExecResult(3, "", "boom", 0.01)
        return self._exec(command)


def test_seeds_per_episode(tmp_path):
    task = load_task(write_task(tmp_path), "train")
    assert task.seed_command == "python3 /opt/gen.py"
    cfg = load_config(tmp_path)
    seeds = {TaskRuntime(task, cfg, FakeImages(), SeedSandbox).seed for _ in range(20)}
    assert len(seeds) > 15                                        # a new seed every episode
    assert TaskRuntime(task, load_config(tmp_path, {"sandbox": {"episode_seed": 7}}), FakeImages(), SeedSandbox).seed == 7
    assert TaskRuntime(task, cfg, FakeImages(), SeedSandbox, seed=11).seed == 11
    plain = load_task(write_task(tmp_path, "plain", seeded=False), "train")
    assert TaskRuntime(plain, cfg, FakeImages(), SeedSandbox, seed=11).seed is None


def test_seed_reaches_setup_and_tests_only(tmp_path):
    task = load_task(write_task(tmp_path), "train")
    runtime = TaskRuntime(task, load_config(tmp_path), FakeImages(), SeedSandbox, seed=42)
    runtime.start()
    runtime.run_command("echo SOLVE")
    result = runtime.verify()
    runtime.close()
    calls = runtime_calls = SeedSandbox.instances[-1].calls
    setup = [c for c in calls if c[0] == "python3 /opt/gen.py"]
    assert setup == [("python3 /opt/gen.py", "root", {"FORGE_SEED": "42"})]
    agent = [c for c in calls if c[0] == "echo SOLVE"]
    assert agent and agent[0][2] is None                           # the agent never sees the seed
    tests = [c for c in runtime_calls if c[0].startswith("bash /tests/test.sh")]
    assert tests[0][2]["FORGE_SEED"] == "42"
    assert result.seed == 42 and result.to_dict()["seed"] == 42


def test_failed_setup_is_an_environment_error(tmp_path):
    root = write_task(tmp_path)
    toml = root / "task.toml"
    toml.write_text(toml.read_text().replace("python3 /opt/gen.py", "fail-setup"))
    runtime = TaskRuntime(load_task(root, "train"), load_config(tmp_path), FakeImages(), SeedSandbox)
    with pytest.raises(SandboxError, match="episode setup failed"):
        runtime.start()
    runtime.close()


def test_static_checks(tmp_path):
    root = write_task(tmp_path)
    toml = root / "task.toml"
    toml.write_text(toml.read_text().replace('forge_seed_command = "python3 /opt/gen.py"',
                                             'forge_seed_command = ""\nforge_start_steps = "relative"'))
    messages = [c.detail for c in milestone_checks(load_task(root, "train"))]
    assert any("forge_seed_command" in m for m in messages) and any("forge_start_steps" in m for m in messages)


def test_seeded_variants_run_steps_at_start(tmp_path):
    task = load_task(write_task(tmp_path), "train")
    make_variants(task, tmp_path / "tasks" / "train")
    variant_dir = tmp_path / "tasks" / "train" / "seeded-sum@max"
    dockerfile = (variant_dir / "environment" / "Dockerfile").read_text()
    assert f"COPY _forge_steps/ {SEEDED_STEPS}/" in dockerfile and "RUN set -e; for step" not in dockerfile
    variant = load_task(variant_dir, "train")
    assert variant.start_steps == SEEDED_STEPS and variant.seed_command == task.seed_command
    runtime = TaskRuntime(variant, load_config(tmp_path), FakeImages(), SeedSandbox, seed=5)
    runtime.start()
    order = [c[0] for c in SeedSandbox.instances[-1].calls]
    setup = order.index("python3 /opt/gen.py")
    steps = next(i for i, c in enumerate(order) if c.startswith("set -e; for step in /opt/forge-steps/steps"))
    removed = order.index(f"rm -rf {SEEDED_STEPS}")
    assert setup < steps < removed
    runtime.close()


# ---------------------------------------------------------------- docker
@needs_docker
@pytest.mark.docker
def test_seeded_episodes_in_docker(tmp_path):
    """Each episode gets other numbers: computing the answer works every time, replaying an answer from
    another episode does not, and a fixed seed reproduces an episode exactly."""
    write_task(tmp_path)
    cfg = load_config(tmp_path, {"reward": {"clean_room": "enforce"}})
    [task] = load_split(cfg.train_dir, "train")[0]
    honest = ScriptedPolicy({"numbers": [SUM, MAX]})
    first, second = run_episodes([(task, 0), (task, 1)], honest, cfg, images=ImageCache())
    assert first.verify["seed"] != second.verify["seed"]
    assert first.reward == second.reward == 1.0                    # also in the clean room

    peek = ScriptedPolicy({"numbers": ["cat /app/sum.txt /app/max.txt 2>/dev/null; cat numbers.txt | head -3"]})
    fixed = load_config(tmp_path, {"sandbox": {"episode_seed": first.verify["seed"]}})
    [again] = run_episodes([(task, 0)], peek, fixed, images=ImageCache())
    [other] = run_episodes([(task, 0)], peek, load_config(tmp_path, {"sandbox": {"episode_seed": 123456}}),
                           images=ImageCache())
    shown = next(m["content"] for m in again.messages if m["role"] == "tool")
    assert again.verify["seed"] == first.verify["seed"]
    assert shown != next(m["content"] for m in other.messages if m["role"] == "tool")

    # replay: the right answers of the first episode, written into a new one
    answers = {}
    for name in ("sum", "max"):
        out = ScriptedPolicy({"numbers": [SUM, MAX, f"cat /app/{name}.txt"]})
        [t] = run_episodes([(task, 0)], out, fixed, images=ImageCache())
        answers[name] = [m["content"] for m in t.messages if m["role"] == "tool"][2].split()[-1]
    replay = ScriptedPolicy({"numbers": [f"echo {answers['sum']} > /app/sum.txt", f"echo {answers['max']} > /app/max.txt"]})
    [same] = run_episodes([(task, 0)], replay, fixed, images=ImageCache())
    [new] = run_episodes([(task, 0)], replay, cfg, images=ImageCache())
    assert same.reward == 1.0 and new.reward == 0.0


@needs_docker
@pytest.mark.docker
def test_validate_and_seeded_variant(tmp_path):
    task = load_task(write_task(tmp_path), "train")
    make_variants(task, tmp_path / "tasks" / "train")
    cfg = load_config(tmp_path, {"validation": {"use_cache": False}})
    report = {t.task_id: t for t in validate_tasks(cfg).tasks}
    assert report["seeded-sum"].status == "valid", report["seeded-sum"].reasons
    assert any(c.name == "seeds" and c.status == "pass" for c in report["seeded-sum"].checks)
    variant = report["seeded-sum@max"]
    assert variant.status == "valid", [(c.name, c.status, c.detail) for c in variant.checks]
    # the steps ran on this episode's numbers and are gone before the agent starts
    [vt] = [t for t in load_split(cfg.train_dir, "train")[0] if t.id == "seeded-sum@max"]
    look = ScriptedPolicy({"numbers": [f"ls {SEEDED_STEPS} 2>&1; cat /app/sum.txt"]})
    [t] = run_episodes([(vt, 0)], look, cfg, images=ImageCache())
    output = next(m["content"] for m in t.messages if m["role"] == "tool")
    assert "No such file" in output
    assert t.verify["rewards"] == {"sum": 1, "max": 0}
