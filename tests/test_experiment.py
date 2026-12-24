"""forge experiment: arms × seeds from one file, shared baseline, held-out evaluations, resume, summary."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forge_rl.cli import app
from forge_rl.experiment import (
    ExperimentError,
    load_experiment,
    nested,
    preflight,
    render_summary,
    run_experiment,
    shares_baseline,
)

from .helpers import make_project

FILE = """\
name: study
project: ..
set:
  model.name: tiny/model
  train.max_steps: 5
arms:
  outcome: {reward.milestones: all}
  mean: {reward.milestones: mean}
seeds: [1, 2]
held_out:
  extra: ../held
preflight: {min_gpus: 1, min_disk_gb: 0}
"""


def write(tmp_path: Path, text: str = FILE) -> Path:
    project = make_project(tmp_path / "project", {"train": ["hello-file"], "test": ["csv-total"]})
    (project / "experiments").mkdir()
    path = project / "experiments" / "study.yaml"
    path.write_text(text)
    (project / "held" / ".forge").mkdir(parents=True)
    return path


def test_plan(tmp_path):
    exp = load_experiment(write(tmp_path))
    runs = exp.runs()
    assert [r.name for r in runs] == ["study-outcome-s1", "study-outcome-s2", "study-mean-s1", "study-mean-s2"]
    assert runs[0].overrides == {"model.name": "tiny/model", "train.max_steps": 5, "reward.milestones": "all",
                                 "train.seed": 1}
    cfg = exp.config(runs[2])
    assert (cfg.reward.milestones, cfg.train.seed, cfg.train.max_steps, cfg.model.name) == ("mean", 1, 5, "tiny/model")
    assert exp.project == (tmp_path / "project").resolve()
    assert exp.held_out == {"extra": (tmp_path / "project" / "held").resolve()}
    assert shares_baseline(exp)
    assert nested({"a.b": 1, "a.c": 2, "d": 3}) == {"a": {"b": 1, "c": 2}, "d": 3}
    one_seed = load_experiment(write(tmp_path / "b", FILE.replace("seeds: [1, 2]", "seeds: [7]")))
    assert [r.name for r in one_seed.runs()] == ["study-outcome", "study-mean"]


@pytest.mark.parametrize(("change", "message"), [
    ("seeds: [1, 2]\nbogus: 1", "unknown key"),
    ("seeds: [one]", "seeds must be"),
    ("seeds: [1, 2]\nname: 'a b'", "name may contain"),
])
def test_bad_files(tmp_path, change, message):
    with pytest.raises(ExperimentError, match=message):
        load_experiment(write(tmp_path, FILE.replace("seeds: [1, 2]", change)))


def test_baseline_is_shared_only_for_training_settings(tmp_path):
    exp = load_experiment(write(tmp_path))
    assert shares_baseline(exp)
    exp.arms["mean"]["eval.attempts"] = 3
    assert not shares_baseline(exp)
    exp.arms["mean"].pop("eval.attempts")
    exp.share_baseline = False
    assert not shares_baseline(exp)


def test_preflight(tmp_path):
    exp = load_experiment(write(tmp_path))
    checks = {c.name: c for c in preflight(exp, docker_check=lambda _: (True, "fake docker"),
                                           gpus=lambda: [{"name": "A100", "memory_gb": 80}])}
    assert all(checks[n].ok for n in ("configs", "docker", "gpus", "disk", "train tasks", "test tasks"))
    assert not checks["held-out extra"].ok and "forge validate" in checks["held-out extra"].detail
    (exp.held_out["extra"] / ".forge" / "validation.json").write_text("{}")
    no_gpu = {c.name: c for c in preflight(exp, docker_check=lambda _: (False, "no daemon"), gpus=lambda: [])}
    assert not no_gpu["docker"].ok and not no_gpu["gpus"].ok and no_gpu["held-out extra"].ok
    assert "gpus" not in {c.name for c in preflight(exp, require_gpu=False, docker_check=lambda _: (True, ""),
                                                     gpus=lambda: [])}
    broken = load_experiment(write(tmp_path / "x", FILE.replace("{reward.milestones: mean}",
                                                                "{reward.milestones: sometimes}")))
    assert any(c.name == "config mean" and not c.ok for c in preflight(broken))


class FakePipeline:
    """Stands in for forge run: writes what the stages would write."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, run, stages, log=print):
        self.calls.append(run.name)
        evals = run.dir / "eval"
        evals.mkdir(parents=True, exist_ok=True)
        if not (evals / "baseline.json").is_file():
            (evals / "baseline.json").write_text(json.dumps({"pass@1": 0.25, "composition": {
                "seen": {"pass@1": 0.5}, "unseen": {"pass@1": 0.0}}, "milestone_progress": 0.4}))
            run.state.setdefault("ran_baseline", True)
        gain = 0.25 if "outcome" in run.name else 0.5
        (evals / "final.json").write_text(json.dumps({
            "pass@1": 0.25 + gain, "episodes": 10, "episodes_with_flags": 1, "milestone_progress": 0.7,
            "composition": {"seen": {"pass@1": 0.75}, "unseen": {"pass@1": gain}}}))
        (run.dir / "grpo" / "final").mkdir(parents=True, exist_ok=True)
        (run.dir / "grpo" / "final" / "adapter_config.json").write_text("{}")
        for stage in ("validate", "baseline", "train", "evaluate", "report"):
            run.mark(stage, "done")


def test_run_shares_the_baseline_evaluates_held_out_and_resumes(tmp_path):
    exp = load_experiment(write(tmp_path))
    pipeline, commands = FakePipeline(), []

    def execute(command):
        commands.append(command)
        label = command[command.index("--label") + 1]
        project = Path(command[command.index("--project") + 1])
        (project / ".forge" / "evals").mkdir(parents=True, exist_ok=True)
        score = 0.1 if label.endswith("-baseline") else 0.3
        (project / ".forge" / "evals" / f"{label}.json").write_text(json.dumps({"pass@1": score}))
        return 0

    summary = run_experiment(exp, pipeline=pipeline, execute=execute, log=lambda *_: None)
    runs_dir = exp.config(exp.runs()[0]).runs_dir
    assert pipeline.calls == [r.name for r in exp.runs()]
    # only the first run evaluated its baseline; the others got a copy
    for run in exp.runs()[1:]:
        assert json.loads((runs_dir / run.name / "eval" / "baseline.json").read_text())["pass@1"] == 0.25
    labels = [c[c.index("--label") + 1] for c in commands]
    assert labels == ["study-baseline", *[r.name for r in exp.runs()]]
    adapter = commands[1][commands[1].index("--adapter") + 1]
    assert adapter == str(runs_dir / "study-outcome-s1" / "grpo" / "final")
    assert "--adapter" not in commands[0]                                   # the base model alone
    rows = {r["run"]: r for r in summary["runs"]}
    assert rows["study-mean-s1"]["final"] == 0.75 and rows["study-mean-s1"]["final_unseen"] == 0.5
    assert rows["study-outcome-s2"]["baseline_unseen"] == 0.0 and rows["study-outcome-s2"]["final_flagged"] == 0.1
    assert rows["study-mean-s2"]["held_out"] == {"extra": 0.3}
    assert summary["held_out_baseline"] == {"extra": 0.1}
    text = (exp.out_dir / "summary.md").read_text()
    assert "| mean | 1 | 0.250 | 0.750 | 0.500 → 0.750 | 0.000 → 0.500 | 0.400 → 0.700 | 10% | 0.300 |" in text
    assert "Held-out, base model: extra 0.100" in text and "share the first run's baseline" in text

    # again: the pipeline is asked to continue every run, nothing is evaluated twice
    commands.clear()
    run_experiment(exp, pipeline=pipeline, execute=execute, log=lambda *_: None)
    assert commands == []
    only = run_experiment(exp, only=["mean"], pipeline=pipeline, execute=execute, log=lambda *_: None)
    assert pipeline.calls[-2:] == ["study-mean-s1", "study-mean-s2"] and len(only["runs"]) == 4
    with pytest.raises(ExperimentError, match="no arm named"):
        run_experiment(exp, only=["nope"], pipeline=pipeline, execute=execute)


def test_a_failed_held_out_evaluation_stops(tmp_path):
    exp = load_experiment(write(tmp_path))
    with pytest.raises(ExperimentError, match="held-out evaluation study-baseline"):
        run_experiment(exp, pipeline=FakePipeline(), execute=lambda c: 1, log=lambda *_: None)


def test_summary_before_anything_ran(tmp_path):
    from forge_rl.experiment import summarize_experiment
    exp = load_experiment(write(tmp_path))
    text = render_summary(summarize_experiment(exp))
    assert "| outcome | 1 | - | - | - → - |" in text and "`study-outcome-s1`: not started" in text


def test_cli_plan_and_status(tmp_path):
    path = write(tmp_path)
    runner = CliRunner()
    planned = runner.invoke(app, ["experiment", "plan", str(path)])
    assert planned.exit_code == 0, planned.output
    assert "study-mean-s2" in planned.output and "evaluated once and shared" in planned.output
    status = runner.invoke(app, ["experiment", "status", str(path)])
    assert status.exit_code == 0 and "not started" in status.output
    bad = runner.invoke(app, ["experiment", "plan", str(tmp_path / "missing.yaml")])
    assert bad.exit_code == 1 and "no experiment file" in bad.output
