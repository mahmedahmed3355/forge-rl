"""forge validate --harbor: Harbor's own task model, linter and harness agree with forge."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("harbor.models.task.task")

from forge_rl.cli import app
from forge_rl.config import load_config
from forge_rl.env.docker import docker_available
from forge_rl.tasks.harbor import read_and_lint, run_checks
from forge_rl.tasks.loader import load_task

from .helpers import make_project

EXAMPLE = Path(__file__).resolve().parents[1] / "forge_rl" / "templates" / "examples" / "train" / "hello-file"


def test_read_and_lint(tmp_path):
    task = load_task(EXAMPLE, "train")
    allowed = set(load_config(tmp_path).validation.harbor_allow_lint)
    [check] = read_and_lint(task, allowed)
    assert check.status == "pass" and "like forge" in check.detail
    strict = read_and_lint(task, set())
    assert any(c.name == "harbor-lint" and c.status == "fail" and "unpinned-image" in c.detail for c in strict)


def test_a_difference_is_a_failure(tmp_path, monkeypatch):
    task = load_task(EXAMPLE, "train")
    monkeypatch.setattr(type(task), "workdir", property(lambda self: "/elsewhere"))
    checks = read_and_lint(task, {"unpinned-image", "shared-verifier"})
    assert any(c.status == "fail" and "workdir differently" in c.detail for c in checks)


def test_cli(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"], "test": ["csv-total"]})
    result = CliRunner().invoke(app, ["validate", "--project", str(project), "--no-docker", "--harbor"])
    assert result.exit_code == 0, result.output
    report = json.loads((project / ".forge" / "validation.json").read_text())
    assert all(any(c["name"] == "harbor" and c["status"] == "pass" for c in t["checks"]) for t in report["tasks"])


@pytest.mark.docker
@pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")
def test_harbor_runs_oracle_and_nop():
    checks = run_checks(load_task(EXAMPLE, "train"))
    text = " ".join(c.detail for c in checks)
    if "is not supported by EnvironmentType.DOCKER" in text:
        pytest.skip("this Docker host cannot enforce no-network for Harbor")
    assert [c.status for c in checks] == ["pass", "pass"], text
    assert "oracle agent: reward 1" in checks[0].detail and "nop agent: reward 0" in checks[1].detail
