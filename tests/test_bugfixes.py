"""Bug-fix training tasks made from a training task's mutants (forge tasks bugfixes)."""
from __future__ import annotations

import pytest

from forge_rl.agent.loop import run_episodes
from forge_rl.config import load_config
from forge_rl.env.docker import ImageCache, docker_available
from forge_rl.env.runtime import TaskRuntime
from forge_rl.tasks.bugfixes import FOLDER, HIDDEN, IN_IMAGE, make_bugfixes
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.tasks.tools import TaskToolError
from forge_rl.tasks.validate import FAIL, PASS, _nop_milestone_check, static_checks, validate_tasks

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy
from .test_milestones import make_task
from .test_seeds import MAX, write_task

needs_docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")


def with_mutants(task_dir, mutants):
    folder = task_dir / "solution" / "mutants"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in mutants.items():
        (folder / f"{name}.sh").write_text(text)
    (task_dir / "solution" / "solve.sh").write_text("bash /solution/steps/all.sh\n")
    (task_dir / "solution" / "steps").mkdir(exist_ok=True)
    (task_dir / "solution" / "steps" / "all.sh").write_text("true\n")


STALE = ("# forge-mutant: must-fail cache\n# forge-mutant: requirement invalidate the key when the order changes\n"
         "bash /solution/solve.sh\nsed -i s/invalidate/pass/ /app/cache.py\n")


def test_bugfix_tasks(tmp_path):
    task = make_task(tmp_path / "train", "orders", {"forge_readonly": ["docs/**"]})
    (task.path / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\nUSER 1000\n")
    with_mutants(task.path, {"stale-cache": STALE,
                             "hardcoded": "# forge-mutant: max-reward 0\necho 1 > /logs/verifier/reward.txt\n",
                             "deploy-and-cache": "# forge-mutant: must-fail cache deploy\nbash /solution/solve.sh\n",
                             "bad": "# forge-mutant: must-fail nope\ntrue\n"})
    out = tmp_path / "train"
    result = make_bugfixes(load_task(task.path, "train"), out)
    assert result.created == ["orders~deploy-and-cache", "orders~stale-cache"]
    assert any(r.startswith("hardcoded: no must-fail") for r in result.ignored)
    assert any(r.startswith("bad: must-fail names unknown") for r in result.ignored)

    bug = load_task(out / "orders~stale-cache", "train")
    assert bug.id == "orders~stale-cache" and bug.milestones == task.milestones
    assert bug.broken_milestones == ("cache",) and bug.done_milestones == ("api",) and bug.generated
    assert bug.metadata["forge_bugfix_of"] == "orders" and bug.metadata["forge_mutant"] == "stale-cache"
    assert bug.metadata["forge_readonly"] == ["docs/**"] and bug.start_steps is None   # not seeded
    assert bug.instruction.startswith("# Bug report")
    assert "What was noticed: invalidate the key when the order changes." in bug.instruction
    assert bug.instruction.rstrip().endswith("Fix the service.")          # the original instruction follows
    assert not (bug.path / "solution" / "mutants").exists()               # no mutants of its own
    assert (bug.path / "solution" / "solve.sh").is_file()                 # the original reference solution
    copied = bug.path / "environment" / FOLDER
    assert (copied / "solution" / f"solve.sh{HIDDEN}").is_file() and not list(copied.rglob("solve.sh"))
    assert (copied / "solution" / "mutants" / "stale-cache.sh").is_file()
    assert "bash /solution/mutants/stale-cache.sh" in (copied / "steps" / "01-stale-cache.sh").read_text()
    dockerfile = (bug.path / "environment" / "Dockerfile").read_text()
    assert dockerfile.index("expose.sh") < dockerfile.index("USER 1000\nRUN set -e") < dockerfile.index(
        f"rm -rf {IN_IMAGE} /solution")
    assert dockerfile.rstrip().endswith("USER 1000")
    assert all(c.status != FAIL for c in static_checks(bug)), static_checks(bug)
    both = load_task(out / "orders~deploy-and-cache", "train")
    assert both.broken_milestones == ("cache", "deploy") and both.done_milestones == ("api",)

    quiet = make_bugfixes(load_task(task.path, "train"), tmp_path / "quiet", hint=False, mutants=["stale-cache"])
    assert quiet.created == ["orders~stale-cache"]
    assert "What was noticed" not in (tmp_path / "quiet" / "orders~stale-cache" / "instruction.md").read_text()
    assert make_bugfixes(load_task(task.path, "train"), out).skipped == result.created


def test_bugfix_tasks_refuse(tmp_path):
    held_out = make_task(tmp_path / "test", "held-out", split="test")
    with_mutants(held_out.path, {"stale-cache": STALE})
    with pytest.raises(TaskToolError, match="only from training tasks"):
        make_bugfixes(load_task(held_out.path, "test"), tmp_path)
    task = make_task(tmp_path / "train", "orders")
    with_mutants(task.path, {"stale-cache": STALE})
    make_bugfixes(load_task(task.path, "train"), tmp_path / "train")
    bug = load_task(tmp_path / "train" / "orders~stale-cache", "train")
    with pytest.raises(TaskToolError, match="made by forge"):
        make_bugfixes(bug, tmp_path)
    from forge_rl.tasks.variants import make_variants
    with pytest.raises(TaskToolError, match="bug-fix task"):
        make_variants(bug, tmp_path)
    with pytest.raises(TaskToolError, match="no mutant named"):
        make_bugfixes(load_task(task.path, "train"), tmp_path / "x", mutants=["nope"])


def test_nop_check_for_bugfix_tasks(tmp_path):
    task = make_task(tmp_path, "b", {"forge_broken_milestones": ["cache"], "forge_mutant": "stale-cache"})
    ok = _nop_milestone_check(task, {"api": 1, "cache": 0, "deploy": 0})
    assert ok.status == PASS and "breaks cache" in ok.detail
    assert _nop_milestone_check(task, {"api": 1, "cache": 0, "deploy": 1}).status == PASS   # later ones may pass
    intact = _nop_milestone_check(task, {"api": 1, "cache": 1, "deploy": 0})
    assert intact.status == FAIL and "did not break" in intact.detail
    wider = _nop_milestone_check(task, {"api": 0, "cache": 0, "deploy": 0})
    assert wider.status == FAIL and "also breaks api" in wider.detail
    wrong = make_task(tmp_path, "w", {"forge_broken_milestones": ["nope"]})
    assert any(c.name == "milestones" and c.status == FAIL for c in static_checks(wrong))


def test_seeded_bugfix_applies_the_mutant_at_start(tmp_path):
    task = load_task(write_task(tmp_path), "train")
    with_mutants(task.path, {})
    (task.path / "solution" / "mutants" / "wrong-max.sh").write_text(
        "# forge-mutant: must-fail max\nbash /solution/solve.sh\necho 0 > /app/max.txt\n")
    make_bugfixes(load_task(task.path, "train"), tmp_path / "tasks" / "train")
    bug = load_task(tmp_path / "tasks" / "train" / "seeded-sum~wrong-max", "train")
    assert bug.start_steps == IN_IMAGE and bug.seed_command == task.seed_command
    runtime = TaskRuntime(bug, load_config(tmp_path), FakeImages(), FakeSandbox, seed=3)
    commands = runtime._seed_commands()
    assert [user for _, user in commands] == ["root", "root", None, "root"]
    assert commands[1][0] == f"bash {IN_IMAGE}/expose.sh" and commands[3][0] == f"rm -rf {IN_IMAGE} /solution"


# ---------------------------------------------------------------- docker
def _docker_task(tmp_path, seeded):
    task = load_task(write_task(tmp_path, "sum-max", seeded=seeded), "train")
    (task.path / "solution" / "mutants").mkdir()
    (task.path / "solution" / "mutants" / "wrong-max.sh").write_text(
        "# forge-mutant: must-fail max\n# forge-mutant: requirement max.txt holds the largest number\n"
        "bash /solution/solve.sh\necho 0 > /app/max.txt\n")
    (task.path / "solution" / "mutants" / "no-op.sh").write_text("# forge-mutant: must-fail sum\nbash /solution/solve.sh\n")
    if not seeded:   # the numbers are made at build instead
        dockerfile = task.path / "environment" / "Dockerfile"
        dockerfile.write_text(dockerfile.read_text() + "ENV FORGE_SEED=7\nRUN python3 /opt/gen.py && "
                              "chown 1000:1000 /app/numbers.txt\n")
        for name in ("gen.py",):
            path = task.path / "tests" / name
            path.write_text(path.read_text().replace('os.environ["FORGE_SEED"]', 'os.environ.get("FORGE_SEED", 7)'))
    return task


@needs_docker
@pytest.mark.docker
@pytest.mark.parametrize("seeded", [True, False])
def test_bugfix_tasks_in_docker(tmp_path, seeded):
    task = _docker_task(tmp_path, seeded)
    make_bugfixes(load_task(task.path, "train"), tmp_path / "tasks" / "train")
    cfg = load_config(tmp_path, {"validation": {"use_cache": False}})
    report = {t.task_id: t for t in validate_tasks(cfg).tasks}
    good = report["sum-max~wrong-max"]
    assert good.status == "valid", [(c.name, c.status, c.detail) for c in good.checks]
    assert any(c.name == "nop" and c.status == "pass" and "breaks max" in c.detail for c in good.checks)
    noop = report["sum-max~no-op"]           # the mutant breaks nothing: the image is not broken
    assert noop.status == "invalid" and any("did not break" in c.detail for c in noop.checks if c.name == "nop")

    [bug] = [t for t in load_split(cfg.train_dir, "train")[0] if t.id == "sum-max~wrong-max"]
    look = ScriptedPolicy({"numbers": ["ls /solution /opt/forge-bug 2>&1; cat /app/max.txt"]})
    [seen] = run_episodes([(bug, 0)], look, cfg, images=ImageCache())
    output = next(m["content"] for m in seen.messages if m["role"] == "tool")
    assert output.count("No such file") == 2 and output.rstrip().endswith("0")   # the bug, and nothing else
    [fixed] = run_episodes([(bug, 0)], ScriptedPolicy({"numbers": [MAX]}), cfg, images=ImageCache())
    assert fixed.reward == 1.0 and fixed.verify["rewards"] == {"sum": 1, "max": 1}
