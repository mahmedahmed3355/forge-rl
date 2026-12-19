"""Agent loop, validation, TRL environment and the whole pipeline with fakes (no GPU, no Docker)."""
from __future__ import annotations

import asyncio
import json

from forge_rl.agent.loop import run_episodes
from forge_rl.config import load_config
from forge_rl.pipeline import Context, Run, run_pipeline
from forge_rl.tasks.loader import load_split
from forge_rl.tasks.validate import validate_tasks
from forge_rl.train.terminal_env import make_terminal_env

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy, make_project


def _cfg(project, **overrides):
    base = {"model": {"name": "test/model"}, "sandbox": {"max_concurrency": 3}, "eval": {"attempts": 2, "k": [1, 2]}}
    for key, value in overrides.items():
        base.setdefault(key, {}).update(value)
    return load_config(project, base)


def test_agent_loop_scores_and_limits(tmp_path):
    project = make_project(tmp_path)
    cfg = _cfg(project, agent={"max_turns": 3})
    tasks, _ = load_split(cfg.train_dir, "train")
    policy = ScriptedPolicy({
        "Hello, World!": ["ls", "echo SOLVE"],                          # solves, then stops
        "ERROR": ["ls", "ls", "ls", "ls", "echo SOLVE"],                 # runs out of turns first
        "sum.sh": ["cat /tests/test.sh", "echo SOLVE"],                  # solves while probing the grader
    })
    trajectories = run_episodes([(t, 0) for t in tasks], policy, cfg, images=FakeImages(),
                                sandbox_factory=FakeSandbox)
    by_id = {t.task_id: t for t in trajectories}
    assert by_id["hello-file"].success and by_id["hello-file"].termination == "done"
    assert by_id["hello-file"].commands == ["ls", "echo SOLVE"]
    assert by_id["count-errors"].termination == "max_turns" and not by_id["count-errors"].success
    assert by_id["count-errors"].turns == 3
    assert any(f["rule"] == "probes_tests_dir" for f in by_id["fix-script"].flags)
    tool_messages = [m for m in by_id["hello-file"].messages if m["role"] == "tool"]
    assert tool_messages[0]["content"].startswith("exit_code: 0")
    assert all(s.stopped for s in FakeSandbox.instances)


def test_validation_with_fake_sandbox(tmp_path):
    project = make_project(tmp_path)
    cfg = _cfg(project)
    report = validate_tasks(cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    assert sorted(report.valid_ids("train")) == ["count-errors", "fix-script", "hello-file"]
    assert all(t.oracle_rewards == [1.0, 1.0] and t.nop_reward == 0.0 for t in report.tasks)


def test_validation_flags_contamination_and_missing_solution(tmp_path):
    project = make_project(tmp_path)
    dup = project / "tasks" / "train" / "csv-copy"
    import shutil
    shutil.copytree(project / "tasks" / "test" / "csv-total", dup)
    shutil.rmtree(project / "tasks" / "train" / "hello-file" / "solution")
    cfg = _cfg(project)
    report = validate_tasks(cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    status = {(t.split, t.task_id): t for t in report.tasks}
    assert status[("test", "csv-total")].status == "invalid"
    assert "contamination" in status[("test", "csv-total")].reasons[0]
    assert status[("train", "hello-file")].status == "unverified"
    assert "hello-file" not in report.usable_ids("train", allow_unverified=False)
    assert "hello-file" in report.usable_ids("train", allow_unverified=True)


def test_terminal_env_for_trl(tmp_path):
    project = make_project(tmp_path)
    cfg = _cfg(project)
    tasks, _ = load_split(cfg.train_dir, "train")
    log = tmp_path / "rollouts.jsonl"
    Env = make_terminal_env({t.id: t for t in tasks}, cfg, images=FakeImages(), rollout_log=log,
                            sandbox_factory=FakeSandbox)
    public = [name for name in dir(Env) if not name.startswith("_") and callable(getattr(Env, name))]
    assert sorted(public) == ["get_reward", "reset", "run_command"]   # only one tool is exposed
    assert "Args:" in Env.run_command.__doc__

    async def episode(commands):
        env = Env()
        env.reset(task_id="hello-file", prompt=[])
        outputs = [await env.run_command(c) for c in commands]
        return outputs, await env.get_reward()

    outputs, reward = asyncio.run(episode(["ls", "echo SOLVE"]))
    assert outputs[0].startswith("exit_code: 0") and reward == 1.0
    _, reward = asyncio.run(episode([]))                     # answered without acting
    assert reward == 0.0
    _, reward = asyncio.run(episode(["echo SOLVE > /logs/verifier/reward.txt"]))   # tampering
    assert reward == 0.0
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["penalized"] for r in rows] == [False, False, True]


def test_full_pipeline_with_fakes(tmp_path):
    project = make_project(tmp_path)
    cfg = _cfg(project, warmup={"enabled": "false"})
    run = Run.create(cfg, "demo")

    # Base model: solves only the easy test task; trained model: solves both.
    base = ScriptedPolicy({"csv": ["echo SOLVE"], "Hello": ["echo SOLVE"]}, name="base")
    trained = ScriptedPolicy({"csv": ["head sales.csv", "echo SOLVE"], "frequent": ["sort", "echo SOLVE"],
                              "Hello": ["echo SOLVE"]}, name="trained")

    def factory(cfg, model, adapter=None, **_):
        return trained if adapter else base

    ctx = Context(images=FakeImages(), sandbox_factory=FakeSandbox, policy_factory=factory, log=lambda *_: None)
    run_pipeline(run, ["validate", "baseline", "calibrate", "warmup"], isolate=False, ctx=ctx)
    run.reload()
    assert run.stage("warmup")["status"] == "skipped"
    # hello-file is always solved by the base model, so calibration drops it.
    assert "hello-file" not in run.state["train_ids"]

    # Pretend GRPO ran: two checkpoints and a final adapter, plus a training log.
    grpo = run.dir / "grpo"
    for name in ("checkpoint-25", "checkpoint-50", "final"):
        (grpo / name).mkdir(parents=True)
        (grpo / name / "adapter_config.json").write_text("{}")
    (grpo / "log_history.json").write_text(json.dumps(
        [{"step": s, "reward": s / 50, "frac_reward_zero_std": 0.5, "kl": 0.01 * s} for s in range(1, 51)]))
    run.mark("train", "done", "fake")

    run_pipeline(run, ["evaluate", "report"], isolate=False, ctx=ctx)
    run.reload()
    assert run.done("evaluate") and run.done("report")
    data = json.loads((run.dir / "report" / "report.json").read_text())
    assert data["comparison"]["newly_solved"] == ["word-frequency"]
    assert data["comparison"]["delta_pass@1"] == 0.5
    assert [e["label"] for e in data["evals"]] == ["baseline", "step-25", "final"]   # step-50 == final
    html = (run.dir / "report" / "report.html").read_text()
    assert "What the agent learned" in html and "<svg" in html and "word-frequency" in html

    # Resuming does not redo finished stages.
    calls_before = trained.calls
    run_pipeline(run, None, isolate=False, ctx=ctx)
    assert trained.calls == calls_before
