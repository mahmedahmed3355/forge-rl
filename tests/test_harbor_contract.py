"""Contract tests against Harbor itself (skipped unless `harbor` is installed: pip install harbor).

forge-rl reads Harbor task folders with its own loader. These tests parse the same folders with
Harbor's models and linter and check both sides agree on everything forge-rl uses.
"""
from __future__ import annotations

from pathlib import Path

import pytest

harbor_task = pytest.importorskip("harbor.models.task.task")
harbor_lint = pytest.importorskip("harbor.lint")

from forge_rl.tasks.loader import load_task  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "forge_rl" / "templates" / "examples"
TASKS = sorted(EXAMPLES.glob("*/*"))
# Recommendations we deliberately do not follow in tiny examples (pinning needs a registry digest;
# shared verification is demonstrated next to separate verification).
ALLOWED_LINT = {"unpinned-image", "shared-verifier"}


@pytest.mark.parametrize("task_dir", TASKS, ids=[p.name for p in TASKS])
def test_harbor_and_forge_read_tasks_the_same_way(task_dir):
    theirs = harbor_task.Task(task_dir).config
    ours = load_task(task_dir, task_dir.parent.name)
    assert ours.agent_timeout_sec == theirs.agent.timeout_sec
    assert ours.verifier_timeout_sec == theirs.verifier.timeout_sec
    assert ours.agent_user == (str(theirs.agent.user) if theirs.agent.user is not None else None)
    assert ours.workdir == theirs.environment.workdir
    assert ours.network == theirs.environment.network_mode.value
    assert ours.memory_mb == theirs.environment.memory_mb
    mode = theirs.verifier.environment_mode
    assert ours.verifier_mode == (mode.value if mode else "shared")
    assert list(ours.artifacts) == [a if isinstance(a, str) else a.source for a in theirs.artifacts]


@pytest.mark.parametrize("task_dir", TASKS, ids=[p.name for p in TASKS])
def test_examples_pass_harbor_lint(task_dir):
    findings = harbor_lint.lint_task(task_dir)
    unexpected = [f"{f.rule}: {f.message}" for f in findings if str(getattr(f.rule, "value", f.rule)) not in ALLOWED_LINT]
    assert not unexpected
