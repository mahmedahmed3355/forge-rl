"""Milestones: one score per milestone in reward.json, combined by reward.milestones, checked by validate/audit."""
from __future__ import annotations

import json
import textwrap

import pytest

from forge_rl.config import ConfigError, load_config
from forge_rl.env.runtime import TaskRuntime, combine_milestones
from forge_rl.tasks.audit import ProbeResult, TaskAudit, _verdict
from forge_rl.tasks.loader import load_task
from forge_rl.tasks.validate import FAIL, PASS, WARN, dynamic_checks, milestone_checks

from .helpers import FakeImages, FakeSandbox

MILESTONES = ["api", "cache", "deploy"]


def make_task(root, name="orders", metadata=None, split="train"):
    """A minimal Harbor task folder with CrossStack metadata."""
    meta = {"forge_tier": 2, "forge_domains": ["backend", "cache", "deploy"], "forge_milestones": MILESTONES}
    meta.update(metadata or {})
    task = root / name
    for folder in ("environment", "tests", "solution"):
        (task / folder).mkdir(parents=True, exist_ok=True)
    lines = []
    for key, value in meta.items():
        lines.append(f"{key} = {json.dumps(value)}")
    (task / "task.toml").write_text(textwrap.dedent(f"""\
        [task]
        name = "t/{name}"
        [metadata]
        {chr(10).join(lines)}
        [agent]
        user = "1000"
        """))
    (task / "instruction.md").write_text("Fix the service.\n")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task / "tests" / "test.sh").write_text("python3 check.py  # writes /logs/verifier/reward.json\n")
    (task / "solution" / "solve.sh").write_text("true\n")
    return load_task(task, split)


class MilestoneSandbox(FakeSandbox):
    """A command containing FIX:<milestone> fixes that milestone, the oracle fixes all of them, and a variant
    starts with its earlier milestones fixed (as `forge tasks variants` builds it)."""

    broken_steps = False      # pretend the variant's build steps did not finish their milestones
    leaky: tuple[str, ...] = ()   # milestones whose tests pass on the untouched environment

    def __init__(self, task, image, cfg):
        super().__init__(task, image, cfg)
        self.fixed = set() if self.broken_steps else set(task.done_milestones)
        self.json_text = None

    def _exec(self, command, **kw):
        result = super()._exec(command, **kw)
        if command.startswith("bash /tests/test.sh"):
            passed = self.fixed | set(self.leaky) | (set(self.task.milestones) if self.solved else set())
            self.json_text = json.dumps({m: int(m in passed) for m in self.task.milestones})
        for name in self.task.milestones:
            if f"FIX:{name}" in command:
                self.fixed.add(name)
        return result

    def read_file(self, remote_path, timeout=60):
        return self.json_text if remote_path.endswith("reward.json") else None


@pytest.fixture
def cfg(tmp_path):
    return load_config(tmp_path, {"validation": {"oracle_runs": 1}})


def test_combine_modes():
    values = {"api": 1, "cache": 0, "deploy": 1}
    assert combine_milestones(values, MILESTONES, "mean") == pytest.approx(2 / 3)
    assert combine_milestones(values, MILESTONES, "gated") == pytest.approx(1 / 3)   # deploy is not counted
    assert combine_milestones(values, MILESTONES, "all") == 0.0
    assert combine_milestones({"api": 1, "cache": 1, "deploy": 1}, MILESTONES, "all") == 1.0
    assert combine_milestones({"api": 1}, MILESTONES, "mean") == pytest.approx(1 / 3)   # missing counts 0
    assert combine_milestones({"api": 7, "cache": -1}, MILESTONES, "mean") == pytest.approx(1 / 3)  # clamped


def test_config_rejects_unknown_mode(tmp_path):
    with pytest.raises(ConfigError, match=r"reward\.milestones"):
        load_config(tmp_path, {"reward": {"milestones": "sum"}})


def test_task_metadata(tmp_path):
    task = make_task(tmp_path, metadata={"forge_domains": ["deploy", "backend", "cache", "backend"]})
    assert task.milestones == ("api", "cache", "deploy")
    assert task.tier == 2 and task.domains == ("backend", "cache", "deploy")   # sorted, without duplicates
    assert task.start_milestone is None and task.done_milestones == ()
    variant = make_task(tmp_path, "v", {"forge_start_milestone": "deploy"})
    assert variant.done_milestones == ("api", "cache")
    plain = make_task(tmp_path, "p", {"forge_milestones": "api", "forge_tier": "two"})
    assert plain.milestones == () and plain.tier is None


def test_static_checks(tmp_path):
    assert milestone_checks(make_task(tmp_path)) == []
    bad = milestone_checks(make_task(tmp_path, "b", {"forge_milestones": ["api", "api"], "forge_tier": 7,
                                                     "forge_start_milestone": "nope"}))
    statuses = {(c.name, c.status) for c in bad}
    assert ("milestones", FAIL) in statuses and ("metadata", WARN) in statuses
    assert any("forge_start_milestone" in c.detail for c in bad)


def run_checks(task, cfg, sandbox=MilestoneSandbox):
    checks, oracle, nop, _ = dynamic_checks(task, cfg, FakeImages(), sandbox)
    return {c.name: c for c in checks}, oracle, nop


def test_validate_per_milestone(tmp_path, cfg):
    checks, oracle, nop = run_checks(make_task(tmp_path), cfg)
    assert oracle == [1.0] and nop == 0.0
    assert checks["nop"].status == PASS and "every milestone" in checks["nop"].detail

    class Leaky(MilestoneSandbox):
        leaky = ("cache",)
    checks, _, nop = run_checks(make_task(tmp_path, "l"), cfg, Leaky)
    assert checks["nop"].status == WARN and "cache" in checks["nop"].detail

    class AllLeak(MilestoneSandbox):
        leaky = tuple(MILESTONES)
    checks, _, _ = run_checks(make_task(tmp_path, "a"), cfg, AllLeak)
    assert checks["nop"].status == FAIL


def test_validate_variant(tmp_path, cfg):
    variant = make_task(tmp_path, "v", {"forge_start_milestone": "cache"})
    checks, oracle, nop = run_checks(variant, cfg)
    assert oracle == [1.0] and nop == pytest.approx(1 / 3)            # api is done before the agent starts
    assert checks["nop"].status == PASS and "api" in checks["nop"].detail

    class Broken(MilestoneSandbox):
        broken_steps = True
    checks, _, _ = run_checks(variant, cfg, Broken)
    assert checks["nop"].status == FAIL and "did not finish" in checks["nop"].detail


def test_oracle_missing_milestone_key(tmp_path, cfg):
    class Partial(MilestoneSandbox):
        def read_file(self, remote_path, timeout=60):
            return json.dumps({"api": 1, "cache": 1}) if remote_path.endswith("reward.json") else None
    checks, _, _ = run_checks(make_task(tmp_path), cfg, Partial)
    assert checks["oracle"].status == FAIL and "deploy" in checks["oracle"].detail


@pytest.mark.parametrize(("mode", "expected"), [("mean", 2 / 3), ("gated", 1 / 3), ("all", 0.0)])
def test_runtime_uses_the_mode(tmp_path, mode, expected):
    cfg = load_config(tmp_path, {"reward": {"milestones": mode}})
    task = make_task(tmp_path)
    runtime = TaskRuntime(task, cfg, FakeImages(), MilestoneSandbox)
    runtime.start()
    runtime.run_command("echo FIX:api && echo FIX:deploy")
    result = runtime.verify()
    runtime.close()
    assert result.rewards == {"api": 1.0, "cache": 0.0, "deploy": 1.0}
    assert result.reward == pytest.approx(expected)


def test_explicit_reward_key_wins(tmp_path):
    cfg = load_config(tmp_path, {"reward": {"milestones": "all"}})

    class Explicit(MilestoneSandbox):
        def read_file(self, remote_path, timeout=60):
            return json.dumps({"reward": 0.25, "api": 1}) if remote_path.endswith("reward.json") else None
    runtime = TaskRuntime(make_task(tmp_path), cfg, FakeImages(), Explicit)
    runtime.start()
    assert runtime.verify().reward == 0.25
    runtime.close()


def audit(probes, done=()):
    return TaskAudit("t", "train", "error", milestones=MILESTONES, done_milestones=list(done),
                     probes=[ProbeResult(name, sum(m.values()) / 3, "", m) for name, m in probes])


def test_audit_judges_each_milestone(tmp_path, cfg):
    zero = dict.fromkeys(MILESTONES, 0.0)
    robust = audit([("nop", zero), ("empty-outputs", zero)])
    assert _verdict(robust, cfg, False) == "robust"
    weak = audit([("nop", zero), ("empty-outputs", {**zero, "cache": 1.0})])
    assert _verdict(weak, cfg, False) == "weak" and weak.weak_milestones == ["cache"]
    assert "empty-outputs passes milestone cache" in weak.notes
    # a variant starts with api done: every probe passing api is expected, not a weakness
    variant = audit([("nop", {**zero, "api": 1.0}), ("empty-outputs", {**zero, "api": 1.0})], done=["api"])
    assert _verdict(variant, cfg, False) == "robust"
    # doing nothing passing an open milestone is a weakness too
    lazy = audit([("nop", {**zero, "deploy": 1.0})])
    assert _verdict(lazy, cfg, False) == "weak" and lazy.weak_milestones == ["deploy"]
    half = audit([("nop", zero), ("garbage-outputs", {**zero, "api": 0.5})])
    assert _verdict(half, cfg, False) == "partial"
    assert _verdict(audit([("nop", zero)]), cfg, True) == "oracle_failed"


# ------------------------------------------------------------------- variants
def with_steps(task_dir, names=("01-api.sh", "02-cache.sh", "03-deploy.sh")):
    steps = task_dir / "solution" / "steps"
    steps.mkdir(parents=True, exist_ok=True)
    for name in names:
        (steps / name).write_text(f"echo {name}\n")
    (task_dir / "solution" / "helper.patch").write_text("used by a step\n")


def test_variants(tmp_path):
    from forge_rl.tasks.variants import make_variants
    task = make_task(tmp_path / "train", "orders")
    (task.path / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\nUSER 1000\n")
    with_steps(task.path)
    out = tmp_path / "train"
    result = make_variants(load_task(task.path, "train"), out)
    assert result.created == ["orders@cache", "orders@deploy"]

    deploy = load_task(out / "orders@deploy", "train")
    assert deploy.start_milestone == "deploy" and deploy.done_milestones == ("api", "cache")
    assert deploy.metadata["forge_variant_of"] == "orders" and deploy.milestones == task.milestones
    copied = deploy.path / "environment" / "_forge_steps"
    assert sorted(p.name for p in (copied / "steps").iterdir()) == ["01-api.sh", "02-cache.sh"]
    assert (copied / "helper.patch").is_file() and not (copied / "solve.sh").exists()
    dockerfile = (deploy.path / "environment" / "Dockerfile").read_text()
    assert dockerfile.index("USER 1000\nRUN set -e") < dockerfile.index("rm -rf /tmp/forge-steps")
    assert dockerfile.rstrip().endswith("USER 1000")                  # the original final user comes back
    assert (deploy.path / "solution" / "solve.sh").is_file()          # the variant keeps the full solution
    assert 'name = "t/orders@deploy"' in (deploy.path / "task.toml").read_text()
    cache = load_task(out / "orders@cache", "train")
    assert sorted(p.name for p in (cache.path / "environment" / "_forge_steps" / "steps").iterdir()) == ["01-api.sh"]

    # the variant passes forge validate's static checks (no leaked solve.sh, valid metadata)
    from forge_rl.tasks.validate import static_checks
    assert all(c.status != FAIL for c in static_checks(deploy)), static_checks(deploy)
    assert make_variants(load_task(task.path, "train"), out).skipped == ["orders@cache", "orders@deploy"]


def test_variants_refuse(tmp_path):
    from forge_rl.tasks.tools import TaskToolError
    from forge_rl.tasks.variants import make_variants
    test_task = make_task(tmp_path / "test", "held-out", split="test")
    with_steps(test_task.path)
    with pytest.raises(TaskToolError, match="only from training tasks"):
        make_variants(load_task(test_task.path, "test"), tmp_path)
    wrong = make_task(tmp_path / "train", "wrong")
    with_steps(wrong.path, ("01-api.sh", "02-deploy.sh", "03-cache.sh"))
    with pytest.raises(TaskToolError, match="must match forge_milestones"):
        make_variants(load_task(wrong.path, "train"), tmp_path)
    variant = make_task(tmp_path / "train", "v", {"forge_start_milestone": "cache", "forge_variant_of": "x"})
    with pytest.raises(TaskToolError, match="itself a variant"):
        make_variants(variant, tmp_path)


# ------------------------------------------------------------------- the compositional split
def test_split_rules(tmp_path):
    from forge_rl.tasks.splits import describe, seen_combination, split_issues
    train = [make_task(tmp_path / "train", "a", {"forge_domains": ["backend", "cache"]}),
             make_task(tmp_path / "train", "b", {"forge_domains": ["cuda", "pytorch"], "forge_tier": 2}),
             make_task(tmp_path / "train", "c", {"forge_domains": ["deploy"], "forge_tier": 1})]
    fresh = make_task(tmp_path / "test", "new-combo", {"forge_domains": ["pytorch", "backend"]}, split="test")
    same = make_task(tmp_path / "test", "same-combo", {"forge_domains": ["cache", "backend"]}, split="test")
    unseen = make_task(tmp_path / "test", "unseen", {"forge_domains": ["kubernetes", "cuda"]}, split="test")
    plain = make_task(tmp_path / "test", "plain", {"forge_domains": []}, split="test")
    issues = split_issues(train, [fresh, same, unseen, plain])
    assert len(issues) == 2
    assert "same-combo" in issues[0] and "also a training combination" in issues[0]
    assert "unseen" in issues[1] and "kubernetes" in issues[1]
    assert seen_combination(same, train) is True and seen_combination(fresh, train) is False
    assert describe(train)["tiers"] == {"1": 1, "2": 2}
    assert describe(train)["domain_combinations"]["backend + cache"] == 1


def test_pull_refuses_random_split_of_a_benchmark(tmp_path):
    from forge_rl.tasks.tools import TaskToolError, pull_tasks
    source = tmp_path / "bench"
    make_task(source / "tasks" / "train", "orders")
    project = tmp_path / "project" / "tasks"
    with pytest.raises(TaskToolError, match="Pull each split on its own"):
        pull_tasks(str(source), project, split="auto")
    result = pull_tasks(str(source), project, split="train", subdir="tasks/train")
    assert result.added["train"] == ["orders"]


def test_stats_show_tiers_and_issues(tmp_path):
    from forge_rl.tasks.tools import task_stats
    make_task(tmp_path / "train", "a", {"forge_domains": ["backend", "cache"]})
    make_task(tmp_path / "test", "b", {"forge_domains": ["backend", "cache"]}, split="test")
    stats = task_stats(tmp_path / "train", tmp_path / "test")
    assert stats["train"]["tiers"] == {"2": 1} and stats["train"]["with_milestones"] == 1
    assert len(stats["split_issues"]) == 1


# ------------------------------------------------------------------- results and report
def episode(task, milestones, penalty=0.0, attempt=0):
    from forge_rl.agent.loop import Trajectory
    reward = combine_milestones(milestones, task.milestones, "mean") if task.milestones else 0.0
    return Trajectory(task.id, task.split, "debugging", attempt, "p", [], [], 3, "done", reward * (penalty == 0),
                      reward >= 1 and penalty == 0, verifier_reward=reward, penalty=penalty,
                      verify={"rewards": milestones})


def test_structure_and_report(tmp_path):
    from forge_rl.eval.metrics import structure, summarize
    from forge_rl.report.collect import _structure
    from forge_rl.report.html import _structure_html
    from forge_rl.report.markdown import _structure_md
    train = [make_task(tmp_path / "train", "a", {"forge_domains": ["backend", "cache"]})]
    seen = make_task(tmp_path / "test", "seen", {"forge_domains": ["backend", "cache"]}, split="test")
    unseen = make_task(tmp_path / "test", "unseen", {"forge_domains": ["backend", "cuda"], "forge_tier": 3},
                       split="test")
    full = dict.fromkeys(MILESTONES, 1)
    trajectories = [episode(seen, full), episode(seen, {"api": 1, "cache": 0, "deploy": 0}, attempt=1),
                    episode(unseen, {"api": 1, "cache": 1, "deploy": 0}),
                    episode(unseen, full, penalty=1.0, attempt=1)]          # tampering: every milestone 0
    result = structure(trajectories, [seen, unseen], train)
    assert result["by_combination"]["backend + cache"]["seen_in_train"] is True
    assert result["by_combination"]["backend + cuda"]["seen_in_train"] is False
    assert result["composition"]["seen"]["pass@1"] == 0.5 and result["composition"]["unseen"]["pass@1"] == 0.0
    assert result["by_tier"] == {"2": {"tasks": 1, "pass@1": 0.5, "mean_reward": pytest.approx(2 / 3)},
                                 "3": {"tasks": 1, "pass@1": 0.0, "mean_reward": pytest.approx(1 / 3)}}
    assert result["per_task_milestones"]["unseen"] == {"api": 0.5, "cache": 0.5, "deploy": 0.0}
    assert result["milestone_progress"] == pytest.approx((1 + 1 / 3 + 2 / 3 + 0) / 4)

    summary = summarize(trajectories, [1], 10)
    summary.update({k: v for k, v in result.items() if k != "per_task_milestones"})
    for task_id, milestones in result["per_task_milestones"].items():
        summary["per_task"][task_id]["milestones"] = milestones
    data = _structure(summary, summary)
    assert {r["name"] for r in data["by_combination"]} == {"backend + cache", "backend + cuda"}
    markdown = "\n".join(_structure_md(data))
    assert "## By domain combination" in markdown and "| backend + cuda | no | 1 | 0% | 0% |" in markdown
    assert "| unseen | deploy | 0% | 0% |" in markdown
    page = _structure_html(data)
    assert "<h3>Milestones</h3>" in page and "backend + cuda" in page
    assert _structure(summarize(trajectories, [1], 10), None) is None       # nothing declared, no section


def test_evaluate_writes_structure(tmp_path):
    from forge_rl.eval.evaluate import evaluate

    from .helpers import ScriptedPolicy
    make_task(tmp_path / "tasks" / "train", "a", {"forge_domains": ["backend", "cache"]})
    test_task = make_task(tmp_path / "tasks" / "test", "b", {"forge_domains": ["backend", "cuda"]}, split="test")
    cfg = load_config(tmp_path)
    policy = ScriptedPolicy({"Fix the service": ["echo FIX:api", "echo FIX:cache"]})
    summary = evaluate(cfg, [test_task], policy, label="final", out_dir=tmp_path / "eval", attempts=1,
                       images=FakeImages(), sandbox_factory=MilestoneSandbox)
    assert summary["per_task"]["b"]["milestones"] == {"api": 1.0, "cache": 1.0, "deploy": 0.0}
    assert summary["by_combination"]["backend + cuda"]["seen_in_train"] is False
    assert summary["milestone_progress"] == pytest.approx(2 / 3)
    saved = json.loads((tmp_path / "eval" / "final.json").read_text())
    assert saved["by_combination"] == summary["by_combination"]
