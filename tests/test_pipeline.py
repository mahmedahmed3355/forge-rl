"""Agent loop, validation, TRL environment and the whole pipeline with fakes (no GPU, no Docker)."""
from __future__ import annotations

import asyncio
import json

import pytest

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
    assert data["failures"]["baseline"]["failed"] >= 1 and "Why attempts failed" in html

    # Every evaluation and calibration attempt landed in the project's trajectory store.
    from forge_rl.replay.store import TrajectoryStore
    store = TrajectoryStore(cfg.trajectory_store_dir)
    sources = {r["source"] for r in store.query(run="demo", dedupe=False, include_severe=True)}
    assert sources == {"eval", "calibration"}
    steps = {r["policy_step"] for r in store.query(run="demo", sources=["eval"], dedupe=False)}
    assert steps == {0, 25, 50}
    assert all(r["split"] == "train" for r in store.training_pool({}, dedupe=False) or [])
    store.close()
    assert "Trajectory store" in html

    # Resuming does not redo finished stages.
    calls_before = trained.calls
    run_pipeline(run, None, isolate=False, ctx=ctx)
    assert trained.calls == calls_before


# ------------------------------------------------------------ reward policy, robustness
def test_evaluation_applies_the_same_security_penalty_as_training(tmp_path):
    project = make_project(tmp_path)
    cfg = _cfg(project)
    tasks, _ = load_split(cfg.train_dir, "train")
    hello = [t for t in tasks if t.id == "hello-file"]
    policy = ScriptedPolicy({"Hello": ["echo SOLVE > /logs/verifier/reward.txt"]})
    [trajectory] = run_episodes([(hello[0], 0)], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    assert trajectory.verifier_reward == 1.0 and trajectory.reward == 0.0 and trajectory.penalty == 1.0
    assert not trajectory.success and "security penalty" in trajectory.reward_reasons[0]

    cfg_off = _cfg(project, reward={"penalize_hacking": False})
    [unpenalized] = run_episodes([(hello[0], 0)], policy, cfg_off, images=FakeImages(), sandbox_factory=FakeSandbox)
    assert unpenalized.reward == 1.0


class _BrokenPolicy:
    name = "broken"

    def __init__(self, mode):
        self.mode, self.calls = mode, 0

    def generate(self, conversations, tools):
        self.calls += 1
        if self.mode == "raise":
            raise RuntimeError("CUDA error: device-side assert")
        if self.mode == "interrupt":
            raise KeyboardInterrupt
        return []                                     # "short": fewer replies than conversations

    def close(self):
        pass


def test_policy_failures_become_episode_errors_not_lost_batches(tmp_path, monkeypatch):
    import forge_rl.agent.loop as loop_module
    monkeypatch.setattr(loop_module.time, "sleep", lambda *_: None)
    project = make_project(tmp_path)
    cfg = _cfg(project)
    tasks, _ = load_split(cfg.train_dir, "train")
    for mode, expected in (("raise", "CUDA error"), ("short", "returned 0 replies for 3")):
        FakeSandbox.instances.clear()
        policy = _BrokenPolicy(mode)
        results = run_episodes([(t, 0) for t in tasks], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
        assert len(results) == 3 and all(r.termination == "policy_error" for r in results)
        assert all(expected in r.error for r in results)
        assert all(s.stopped for s in FakeSandbox.instances)


def test_interrupt_still_removes_every_container(tmp_path):
    import pytest
    project = make_project(tmp_path)
    cfg = _cfg(project)
    tasks, _ = load_split(cfg.train_dir, "train")
    FakeSandbox.instances.clear()
    with pytest.raises(KeyboardInterrupt):
        run_episodes([(t, 0) for t in tasks], _BrokenPolicy("interrupt"), cfg, images=FakeImages(),
                     sandbox_factory=FakeSandbox)
    assert FakeSandbox.instances and all(s.stopped for s in FakeSandbox.instances)


def test_tool_registry_in_loop_and_trl_env(tmp_path):
    from forge_rl.agent.tools import TOOLS, schema_for
    project = make_project(tmp_path)
    cfg = _cfg(project, agent={"tools": ["run_command", "read_file", "write_file"]})
    tasks, _ = load_split(cfg.train_dir, "train")
    hello = next(t for t in tasks if t.id == "hello-file")

    class FilePolicy(ScriptedPolicy):
        def generate(self, conversations, tools):
            assert [t["function"]["name"] for t in tools] == ["run_command", "read_file", "write_file"]
            replies = []
            for conversation in conversations:
                done = sum(1 for m in conversation if m["role"] == "assistant" and m.get("tool_calls"))
                calls = [{"type": "function", "function": {"name": "write_file",
                                                           "arguments": {"path": "SOLVE.txt", "content": "hi"}}},
                         {"type": "function", "function": {"name": "read_file", "arguments": {"path": "/tests/test.sh"}}},
                         {"type": "function", "function": {"name": "delete_everything", "arguments": {}}}]
                from forge_rl.agent.policies import PolicyReply
                message = {"role": "assistant", "content": ""}
                if done == 0:
                    message["tool_calls"] = calls
                replies.append(PolicyReply(message))
            return replies

    [trajectory] = run_episodes([(hello, 0)], FilePolicy({}), cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    tool_messages = [m for m in trajectory.messages if m["role"] == "tool"]
    assert [m["name"] for m in tool_messages] == ["write_file", "read_file", "delete_everything"]
    assert "not found" in tool_messages[2]["content"]
    assert trajectory.commands == ["write_file SOLVE.txt", "cat /tests/test.sh"]
    assert any(f["rule"] == "probes_tests_dir" for f in trajectory.flags)

    Env = make_terminal_env({hello.id: hello}, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    public = sorted(n for n in dir(Env) if not n.startswith("_") and callable(getattr(Env, n)))
    assert public == ["get_reward", "read_file", "reset", "run_command", "write_file"]
    try:
        from transformers.utils import get_json_schema
    except ImportError:
        return
    env = Env()
    for name in ("run_command", "read_file", "write_file"):     # TRL's schema == evaluation's schema
        assert get_json_schema(getattr(env, name)) == schema_for(TOOLS[name])


def test_batch_plan_always_forms_whole_groups():
    from forge_rl.train.grpo import batch_plan
    for world in (1, 2, 3, 4, 8):
        for micro in (1, 2, 3, 4, 6):
            for gens in (2, 4, 8, 16):
                plan = batch_plan(4, gens, micro, world)
                assert plan["completions_per_step"] % gens == 0
                assert plan["prompts_per_step"] >= 4
                assert plan["completions_per_step"] == micro * world * plan["gradient_accumulation_steps"]


def test_run_starts_from_an_existing_adapter(tmp_path):
    from forge_rl.config import ConfigError
    project = make_project(tmp_path, {"train": ["hello-file"], "test": ["csv-total"]})
    adapter = project / "my-lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base-7b"}))

    # model.name: auto takes the adapter's base model; a relative path is resolved against the project
    cfg = load_config(project, {"model": {"adapter": "my-lora"}, "warmup": {"enabled": "false"}})
    from forge_rl.config import resolve_auto_model
    assert cfg.model.adapter == str(adapter.resolve()) and resolve_auto_model(cfg) == "org/base-7b"
    with pytest.raises(ConfigError, match="not a LoRA adapter"):
        load_config(project, {"model": {"adapter": "./tasks"}})
    assert load_config(project, {"model": {"adapter": "user/hub-lora"}}).model.adapter == "user/hub-lora"

    merges, loaded = [], []

    def merger(base, lora, out):
        merges.append((base, lora))
        out.mkdir(parents=True, exist_ok=True)
        return out

    def factory(cfg, model, adapter=None, **_):
        loaded.append(model)
        return ScriptedPolicy({"csv": ["echo SOLVE"]}, name=model)

    run = Run.create(cfg, "from-lora")
    ctx = Context(images=FakeImages(), sandbox_factory=FakeSandbox, policy_factory=factory, merger=merger,
                  log=lambda *_: None)
    run_pipeline(run, ["validate", "baseline", "calibrate"], isolate=False, ctx=ctx)
    run.reload()
    start = str(run.dir / "start-model")
    assert merges == [("org/base-7b", str(adapter.resolve()))]          # merged exactly once
    assert run.state["model"] == run.state["policy_base"] == start
    assert set(loaded) == {start}                                       # baseline measured base + adapter
    run_pipeline(run, ["report"], isolate=False, ctx=ctx)
    data = json.loads((run.dir / "report" / "report.json").read_text())
    assert data["run"]["display_model"] == f"org/base-7b + adapter {adapter.resolve()}"
