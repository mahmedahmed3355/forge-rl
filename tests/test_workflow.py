"""Task tools, learning from the store, try / serve and the curriculum (no GPU)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forge_rl.cli import app
from forge_rl.config import load_config
from forge_rl.env.docker import docker_available
from forge_rl.learn import LearnError, collect, dpo_dataset, sft_dataset, training_tasks
from forge_rl.replay.store import TrajectoryStore
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.tasks.tools import assign_splits, find_task_dirs, pull_tasks, scaffold_task, task_stats
from forge_rl.tasks.validate import static_checks, validate_tasks

from .helpers import EXAMPLES, FakeImages, FakeSandbox, ScriptedPolicy, make_project

runner = CliRunner(env={"COLUMNS": "200"})


# ------------------------------------------------------------------ tasks
def test_scaffold_is_a_loadable_task(tmp_path):
    path = scaffold_task(tmp_path, "fix-config", category="ops", difficulty="hard")
    task = load_task(path, "train")
    assert task.category == "ops" and task.difficulty == "hard" and task.agent_user == "1000"
    assert not [c for c in static_checks(task) if c.status == "fail"]
    assert (path / "tests" / "test.sh").stat().st_mode & 0o111
    with pytest.raises(ValueError):
        scaffold_task(tmp_path, "fix-config")
    with pytest.raises(ValueError):
        scaffold_task(tmp_path, "Bad Name")


def test_split_is_stratified_reproducible_and_order_free():
    items = [(f"a{i}", "files") for i in range(10)] + [(f"b{i}", "net") for i in range(5)] + [("c0", "gpu")]
    split = assign_splits(items, 0.2, seed=0)
    test = sorted(n for n, s in split.items() if s == "test")
    assert len(test) == round(0.2 * 16)
    assert sum(n.startswith("a") for n in test) == 2 and sum(n.startswith("b") for n in test) == 1
    assert assign_splits(list(reversed(items)), 0.2, seed=0) == split
    assert assign_splits(items, 0.2, seed=1) != split
    assert set(assign_splits(items[:2], 0.2, 0).values()) == {"train", "test"}      # never an empty test split
    assert set(assign_splits(items, 0.0, 0).values()) == {"train"}


def _source_repo(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    (src / "suite" / "nested").mkdir(parents=True)
    for split in ("train", "test"):
        for task in (EXAMPLES / split).iterdir():
            subprocess.run(["cp", "-r", str(task), str(src / "suite" / task.name)], check=True)
    subprocess.run(["cp", "-r", str(EXAMPLES / "train" / "hello-file"), str(src / "suite" / "nested" / "hello-file")],
                   check=True)
    (src / "suite" / "legacy").mkdir()
    (src / "suite" / "legacy" / "task.yaml").write_text("instruction: x\n")
    (src / "suite" / "csv-total" / "environment" / "leak").symlink_to("/etc/hostname")
    for command in (["git", "init", "-q"], ["git", "add", "-A"],
                    ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "tasks"]):
        subprocess.run(command, cwd=src, check=True)
    return src


def test_pull_from_git(tmp_path):
    src = _source_repo(tmp_path)
    project = tmp_path / "project"
    (project / "tasks" / "test").mkdir(parents=True)
    (project / "tasks" / "test" / "fix-script").mkdir()          # already here, in the other split
    result = pull_tasks(f"file://{src}", project / "tasks", subdir="suite", test_fraction=0.34, seed=3)
    added = result.added["train"] + result.added["test"]
    assert added.count("hello-file") == 1                                      # one id, one task
    assert any("same task id 'hello-file'" in reason for _, reason in result.skipped)
    assert "fix-script" not in added and any(n == "fix-script" for n, _ in result.skipped)
    assert [u[0] for u in result.unreadable] == ["legacy"]
    assert result.ref and len(result.ref) == 40
    assert any("leak" in note for _, note in result.notes)
    assert not any(p.name == "leak" for p in (project / "tasks").rglob("*"))
    sources = json.loads((project / "tasks" / "SOURCES.json").read_text())
    assert {s["task"] for s in sources} == set(added) and all(s["ref"] == result.ref for s in sources)
    for split in ("train", "test"):
        tasks, errors = load_split(project / "tasks" / split, split)
        assert all(e.path.name == "fix-script" for e in errors)              # the placeholder made above
        assert {t.id for t in tasks} >= set(result.added[split])
    again = pull_tasks(str(src / "suite"), project / "tasks", dry_run=True)
    assert not again.added["train"] and not again.added["test"]                # nothing is re-added or moved
    assert len(find_task_dirs(src)) == 7          # 5 tasks, a nested copy, a legacy task


def test_tasks_cli(tmp_path):
    project = make_project(tmp_path)
    result = runner.invoke(app, ["tasks", "new", "my-task", "-p", str(project), "--category", "files"])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["tasks", "new", "word-frequency", "-p", str(project)]).exit_code == 1   # in test split
    result = runner.invoke(app, ["tasks", "stats", "-p", str(project), "--json"])
    stats = json.loads(result.output)
    assert stats["train"]["tasks"] == 4 and stats["test"]["tasks"] == 2
    assert stats["train"]["categories"]["files"] == 2
    assert task_stats(project / "tasks" / "train", project / "tasks" / "test")["train"]["separate_verifier"] == 1


# ------------------------------------------------------------------- learn
def _validated(tmp_path):
    project = make_project(tmp_path)
    cfg = load_config(project, {"model": {"name": "test/model"}})
    report = validate_tasks(cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    report.save(cfg.cache_dir / "validation.json")
    return project, cfg


def test_collect_and_build_learning_data(tmp_path):
    project, cfg = _validated(tmp_path)
    tasks = training_tasks(cfg)
    assert {t.id for t in tasks} == {"hello-file", "count-errors", "fix-script"}
    teacher = ScriptedPolicy({"Hello": ["echo SOLVE"], "ERROR": ["ls", "echo SOLVE"], "sum.sh": ["ls"]}, name="teacher")
    summary = collect(cfg, teacher, tasks, attempts=2, source="teacher", images=FakeImages(),
                      sandbox_factory=FakeSandbox, log=lambda *_: None)
    assert summary["attempts"] == 6 and summary["tasks_solved"] == 2
    store = TrajectoryStore(cfg.trajectory_store_dir)
    assert {r["source"] for r in store.query(dedupe=False)} == {"teacher"}
    store.close()

    rows, n_tasks = sft_dataset(cfg)
    assert n_tasks == 2 and rows                     # duplicates (same behaviour) are dropped
    assert rows[0]["messages"][0]["role"] == "system" and json.loads(rows[0]["tools"])[0]["function"]["name"]
    assert sft_dataset(cfg, sources=["eval"])[0] == []

    # A second policy fails count-errors: now that task has a success and a failure -> a DPO pair.
    weak = ScriptedPolicy({"ERROR": ["cat server.log"]}, name="weak")
    collect(cfg, weak, [t for t in tasks if t.id == "count-errors"], attempts=1, source="self",
            images=FakeImages(), sandbox_factory=FakeSandbox, log=lambda *_: None)
    pairs = dpo_dataset(cfg)
    assert [p["task_id"] for p in pairs] == ["count-errors"]
    result = runner.invoke(app, ["learn", "dpo", "-p", str(project), "--dry-run"])
    assert result.exit_code == 0 and "1 preference pair(s) from 1 task(s)" in result.output, result.output
    result = runner.invoke(app, ["learn", "sft", "-p", str(project), "--dry-run", "--source", "self"])
    assert "0 SFT example(s)" in result.output
    pair = pairs[0]
    assert [m["role"] for m in pair["prompt"]] == ["system", "user"]
    assert pair["chosen"][0]["role"] == "assistant" and pair["chosen"] != pair["rejected"]

    # editing a task drops its old attempts from learning
    instruction = project / "tasks" / "train" / "hello-file" / "instruction.md"
    instruction.write_text(instruction.read_text() + "\nAlso be quick.")
    assert sft_dataset(cfg)[1] == 1
    with pytest.raises(LearnError, match="changed since validation"):
        training_tasks(cfg)


def test_learning_never_uses_test_tasks(tmp_path):
    _, cfg = _validated(tmp_path)
    from forge_rl.agent.loop import run_episodes
    from forge_rl.replay.store import record_from_trajectory
    tests, _ = load_split(cfg.test_dir, "test")
    trajectories = run_episodes([(t, 0) for t in tests], ScriptedPolicy({"csv": ["echo SOLVE"], "frequent": ["echo SOLVE"]}),
                                cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    store = TrajectoryStore(cfg.trajectory_store_dir)
    store.add(record_from_trajectory(t, run="r", source="teacher", task_hash=t.task_hash) for t in trajectories)
    store.close()
    assert sft_dataset(cfg)[0] == []


def test_training_tasks_needs_validation(tmp_path):
    cfg = load_config(make_project(tmp_path), {"model": {"name": "x"}})
    with pytest.raises(LearnError, match="forge validate"):
        training_tasks(cfg)
    assert len(training_tasks(cfg, allow_unvalidated=True)) == 3


# -------------------------------------------------------------- try / serve
def test_loop_streams_messages(tmp_path):
    from forge_rl.agent.loop import run_episodes
    cfg = load_config(make_project(tmp_path, {"train": ["hello-file"]}), {"model": {"name": "x"}})
    [task], _ = load_split(cfg.train_dir, "train")
    seen = []
    run_episodes([(task, 0)], ScriptedPolicy({"Hello": ["ls", "echo SOLVE"]}), cfg, images=FakeImages(),
                 sandbox_factory=FakeSandbox, on_message=lambda t, a, m: seen.append(m["role"]))
    assert seen == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]


@pytest.mark.docker
@pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")
def test_try_command(tmp_path, monkeypatch):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    monkeypatch.setattr("forge_rl.agent.policies.make_local_policy", lambda *a, **k: ScriptedPolicy(
        {"Hello": ["cat /app/hello.txt", "echo 'Hello, World!' > /app/hello.txt"]}, name="scripted"))
    result = runner.invoke(app, ["try", "hello-file", "-p", str(project), "--model", "x"])
    assert result.exit_code == 0, result.output
    assert "run_command" in result.output and "No such file" in result.output
    assert "reward 1" in result.output and "2 tool calls" in result.output


def _tokenizer_dir(path: Path, template: str) -> Path:
    trl = pytest.importorskip("trl")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["ls"] * 5, trainers.BpeTrainer(vocab_size=300, special_tokens=specials,
                                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=specials[1:])
    fast.chat_template = (Path(trl.__file__).parent / "chat_templates" / f"{template}.jinja").read_text()
    fast.save_pretrained(path)
    return path


def test_serve_dry_run(tmp_path):
    model = _tokenizer_dir(tmp_path / "model", "qwen3_coder")
    project = make_project(tmp_path / "p", {"train": ["hello-file"]})
    result = runner.invoke(app, ["serve", "-p", str(project), "--model", str(model), "--dry-run", "--port", "9000"])
    assert result.exit_code == 0, result.output
    assert "--tool-call-parser qwen3_xml" in result.output and "detected" in result.output
    spec = json.loads((Path.cwd() / "agent.json").read_text())
    (Path.cwd() / "agent.json").unlink()
    assert spec["base_url"] == "http://localhost:9000/v1" and spec["tools"][0]["function"]["name"] == "run_command"
    assert spec["system_prompt"] and spec["max_turns"] == 30


def test_serve_a_run_adapter(tmp_path):
    from forge_rl.pipeline import Run
    model = _tokenizer_dir(tmp_path / "model", "qwen2_5")
    project = make_project(tmp_path / "p", {"train": ["hello-file"]})
    cfg = load_config(project, {"model": {"name": str(model)}})
    run = Run.create(cfg, "r1")
    adapter = run.dir / "grpo" / "final"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 48}))
    run.state["adapter"] = str(adapter)
    run.save()
    result = runner.invoke(app, ["serve", "r1", "-p", str(project), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert f"--lora-modules forge-agent={adapter}" in result.output.replace("\n", "")
    assert "--max-lora-rank 64" in result.output and "--tool-call-parser hermes" in result.output
    assert (run.dir / "agent.json").is_file()


# --------------------------------------------------------------- curriculum
def test_curriculum_prefers_learnable_tasks_and_stays_in_sync():
    pytest.importorskip("torch")
    from collections import Counter

    from forge_rl.train.curriculum import Curriculum, CurriculumSampler
    ids = ["solved", "half", "never"]
    ranks = [Curriculum(ids, {"solved": 0.9, "half": 0.5, "never": 0.1}) for _ in range(2)]
    # each rank sees different local results; after a synchronised gather both hold identical statistics
    ranks[0].record("solved", 1.0)
    ranks[0].record("half", 0.0)
    ranks[1].record("half", 1.0)
    ranks[1].record("never", 0.0)
    everything = [list(r.pending) for r in ranks]
    for curriculum in ranks:
        curriculum.sync(gather=lambda local, everything=everything: everything)
    assert ranks[0].weights() == ranks[1].weights()
    assert ranks[0].weight("half") > ranks[0].weight("solved") > ranks[0].min_weight - 1e-9
    samplers = [CurriculumSampler(ids * 2, c, mini_repeat_count=4, batch_size=2, repeat_count=2, seed=7) for c in ranks]
    a, b = list(samplers[0]), list(samplers[1])
    assert a == b and len(a) == len(samplers[0]) == 3 * 2 * 4 * 2
    assert all(len(set(a[i:i + 4])) == 1 for i in range(0, len(a), 4))          # groups of num_generations
    big = CurriculumSampler(ids, ranks[0], mini_repeat_count=1, batch_size=1, seed=0)
    big.num_chunks = 2000
    counts = Counter(ids[i] for i in big)
    assert counts["half"] > counts["solved"] and counts["half"] > counts["never"] and counts["solved"] > 0


def test_curriculum_config():
    with pytest.raises(Exception, match="curriculum"):
        load_config("/tmp", {"train": {"curriculum": "random"}})
    assert load_config("/tmp", {"train": {"curriculum": "learnability"}}).train.curriculum == "learnability"
