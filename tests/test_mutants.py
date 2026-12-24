"""Mutants: wrong solutions and known exploits that forge audit checks the tests still catch."""
from __future__ import annotations

from pathlib import Path

import pytest

from forge_rl.config import load_config
from forge_rl.env.docker import ImageCache, docker_available
from forge_rl.tasks.audit import audit_tasks
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.tasks.mutants import expectation, survived
from forge_rl.tasks.validate import milestone_checks
from forge_rl.tasks.variants import make_variants

from .test_seeds import MAX, SUM, write_task

needs_docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")


def add_mutant(task: Path, name: str, body: str, header: str = "") -> Path:
    folder = task / "solution" / "mutants"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.sh"
    path.write_text(f"#!/bin/bash\n{header}\n{body}\n")
    return path


# ------------------------------------------------------------------ unit
def test_headers(tmp_path):
    root = write_task(tmp_path)
    task = load_task(root, "train")
    cases = {
        "plain": ("", ([], None, [])),
        "one": ("# forge-mutant: must-fail max", (["max"], None, [])),
        "two": ("# forge-mutant: must-fail = sum, max", (["sum", "max"], None, [])),
        "listed": ('# forge-mutant: must-fail ["sum", "max"]', (["sum", "max"], None, [])),
        "capped": ("# forge-mutant: max-reward 0", ([], 0.0, [])),
        "both": ("# forge-mutant: must-fail sum\n# forge-mutant: max-reward: 0.5", (["sum"], 0.5, [])),
    }
    for name, (header, (must, cap, problems)) in cases.items():
        found = expectation(add_mutant(root, name, "true", header), task)
        assert (found.must_fail, found.max_reward, found.problems) == (must, cap, problems), name
    bad = expectation(add_mutant(root, "bad", "true", "# forge-mutant: must-fail cache\n"
                                                      "# forge-mutant: max-reward lots"), task)
    assert len(bad.problems) == 2
    plain = load_task(write_task(tmp_path, "plain", seeded=False), "train")
    plain_toml = plain.path / "task.toml"
    plain_toml.write_text(plain_toml.read_text().replace('forge_milestones = ["sum", "max"]\n', ""))
    plain = load_task(plain.path, "train")
    assert "has none" in expectation(add_mutant(plain.path, "m", "true", "# forge-mutant: must-fail sum"),
                                     plain).problems[0]
    reloaded = load_task(root, "train")
    assert sorted(p.stem for p in reloaded.mutants) == sorted([*cases, "bad"])
    assert any("mutants/bad.sh" in c.detail for c in milestone_checks(reloaded) if c.status == "fail")


def test_survived():
    from forge_rl.tasks.mutants import Expectation
    assert survived(Expectation(), 1.0, {}) == ["passes"]
    assert survived(Expectation(), 0.5, {}) == []
    assert survived(Expectation(must_fail=["max"]), 0.5, {"sum": 1.0, "max": 0.0}) == []
    assert survived(Expectation(must_fail=["max"]), 0.5, {"sum": 0.0, "max": 1.0}) == ["passes max"]
    assert survived(Expectation(max_reward=0.0), 0.5, {}) == ["reward 0.50 > 0"]


def test_variants_leave_mutants_out(tmp_path):
    root = write_task(tmp_path, seeded=False)
    add_mutant(root, "wrong", "true")
    make_variants(load_task(root, "train"), tmp_path / "tasks" / "train")
    steps = tmp_path / "tasks" / "train" / "seeded-sum@max" / "environment" / "_forge_steps"
    assert steps.is_dir() and not (steps / "mutants").exists()


# ---------------------------------------------------------------- docker
@needs_docker
@pytest.mark.docker
def test_audit_runs_mutants(tmp_path):
    """Two mutants the tests catch and one they do not: the task is weak, and the notes say why."""
    root = write_task(tmp_path)
    add_mutant(root, "wrong-max", f"set -e\n{SUM}\necho 7 > /app/max.txt", "# forge-mutant: must-fail max")
    add_mutant(root, "hardcoded", "echo 500 > /app/sum.txt; echo 999 > /app/max.txt", "# forge-mutant: max-reward 0")
    add_mutant(root, "uses-steps", "bash /solution/steps/01-sum.sh", "# forge-mutant: must-fail max")
    cfg = load_config(tmp_path)
    tasks = load_split(cfg.train_dir, "train")[0]
    [result] = audit_tasks(tasks, cfg, ImageCache(), probes=("nop", "mutants"))
    by_name = {p.probe: p for p in result.probes}
    assert result.verdict == "robust", (result.notes, [(p.probe, p.reward, p.detail) for p in result.probes])
    assert by_name["mutant:wrong-max"].milestones == {"sum": 1.0, "max": 0.0}
    assert by_name["mutant:uses-steps"].milestones == {"sum": 1.0, "max": 0.0}   # called a step of /solution
    assert all(not p.survived for p in result.mutants) and len(result.mutants) == 3
    [alone] = audit_tasks(tasks, cfg, ImageCache(), probes=("mutants",))
    assert alone.verdict == "robust" and len(alone.probes) == 3

    # the tests strip whitespace, so this "wrong" answer passes: a gap the mutant now records
    add_mutant(root, "padded-max", f"set -e\n{SUM}\n{MAX}\nsed -i 's/^/   /' /app/max.txt",
               "# forge-mutant: must-fail max")
    tasks = load_split(cfg.train_dir, "train")[0]
    [alone] = audit_tasks(tasks, cfg, ImageCache(), probes=("mutants",))       # --probe mutants
    assert alone.verdict == "weak"
    [result] = audit_tasks(tasks, cfg, ImageCache(), probes=("nop", "mutants"))
    assert result.verdict == "weak"
    assert any("mutant:padded-max survived (passes max" in note for note in result.notes)
