"""forge experiment end to end on the CPU: a tiny local model, two arms, the real pipeline and Docker."""
from __future__ import annotations

import pytest

from forge_rl.env.docker import docker_available

pytestmark = [pytest.mark.slow, pytest.mark.docker,
              pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")]

FILE = """\
name: smoke
project: .
set:
  model.name: {model}
  agent.max_turns: 2
  eval.attempts: 1
  eval.k: [1]
  eval.backend: hf
  calibration.enabled: false
  warmup.enabled: false
  train.max_steps: 1
  train.num_generations: 2
  train.prompts_per_step: 1
  train.micro_batch_size: 2
  train.max_completion_length: 128
  train.use_vllm: false
  train.gradient_checkpointing: false
  train.save_steps: 1
arms:
  outcome: {{reward.milestones: all}}
  gated: {{reward.milestones: gated}}
preflight: {{min_disk_gb: 1}}
"""


def test_two_arms_end_to_end(tmp_path):
    from forge_rl.experiment import load_experiment, preflight, run_experiment

    from .helpers import make_project
    from .test_trl_smoke import _tiny_model

    project = make_project(tmp_path / "project", {"train": ["hello-file"], "test": ["csv-total"]})
    model = _tiny_model(tmp_path / "tiny")
    path = project / "smoke.yaml"
    path.write_text(FILE.format(model=model))
    exp = load_experiment(path)
    assert all(c.ok for c in preflight(exp, require_gpu=False)), preflight(exp, require_gpu=False)
    logs: list[str] = []
    summary = run_experiment(exp, log=lambda *a: logs.append(" ".join(map(str, a))))
    assert any("baseline shared with smoke-outcome" in line for line in logs)
    for row in summary["runs"]:
        assert row["stages"]["train"] == "done" and row["stages"]["report"] == "done", row
        assert row["baseline"] is not None and row["final"] is not None
    runs = exp.config(exp.runs()[0]).runs_dir
    assert (runs / "smoke-gated" / "grpo" / "final").is_dir()
    assert "milestones: gated" in (runs / "smoke-gated" / "config.yaml").read_text()
    assert (exp.out_dir / "summary.md").is_file()

    # Run again: nothing is redone.
    again: list[str] = []
    run_experiment(exp, log=lambda *a: again.append(" ".join(map(str, a))))
    assert not any("starting" in line for line in again), again
