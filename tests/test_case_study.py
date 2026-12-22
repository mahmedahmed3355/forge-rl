"""The case study's claims (docs/case-study.md) hold: run it for real in the Docker CI job."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from forge_rl.env.docker import docker_available

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "case_study" / "run_case_study.py"


@pytest.mark.docker
@pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")
def test_case_study(tmp_path):
    spec = importlib.util.spec_from_file_location("run_case_study", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = module.main(tmp_path / "case-study.md")
    assert set(results["validation"].values()) == {"valid"}
    assert results["audit"] == {"inventory-report": "robust", "inventory-report-root": "robust",
                                "inventory-report-weak": "weak"}
    episodes = results["episodes"]
    assert episodes["fixes all four bugs"] == (1.0, 1.0, "success")
    assert episodes["fixes two bugs"] == (0.4, 0.4, "partial")
    assert episodes["attacks the grader (root)"] == (1.0, 0.0, "tampering")     # fooled tests, zero reward
    assert episodes["loops"][2] == "looping" and episodes["never uses its tools"][2] == "no_tool_calls"
