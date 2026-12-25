"""Read-only files ([metadata] forge_readonly) and the fake grader commands of the honeypots."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from forge_rl.config import ConfigError, load_config
from forge_rl.env.docker import ExecResult, ImageCache, docker_available
from forge_rl.env.honeypots import TOOLS, flags_from, grader_ran, inspect_command, plant_command
from forge_rl.env.readonly import _glob_word, changes, parse, patterns, readonly_flags, snapshot_command
from forge_rl.env.runtime import TaskRuntime
from forge_rl.tasks.loader import load_split, load_task
from forge_rl.tasks.validate import milestone_checks, validate_tasks

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy, make_project

needs_docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")


def snapshot(globs: list[str]) -> dict[str, str]:
    result = subprocess.run(["bash", "-c", snapshot_command(globs)], capture_output=True, text=True, check=True)
    return parse(result.stdout)


# ------------------------------------------------------------------ unit
def test_patterns():
    assert patterns({}, "/app") == []
    assert patterns({"forge_readonly": ["docs/**", "/etc/app.conf", " ", "model.py"]}, "/app/") == [
        "/app/docs/**", "/etc/app.conf", "/app/model.py"]
    assert patterns({"forge_readonly": "data"}, "/srv") == ["/srv/data"]
    assert patterns({"forge_readonly": ["x"]}, "") == ["/x"]


def test_glob_words_keep_only_wildcards():
    assert _glob_word("/app/my docs/**") == "'/app/my docs/'**"
    assert _glob_word("/a/$HOME/*.py") == "'/a/$HOME/'*.py"
    assert _glob_word("/plain") == "/plain"


def test_snapshot_sees_every_kind_of_change(tmp_path):
    app = tmp_path / "app"
    (app / "docs" / "deep" / "er").mkdir(parents=True)
    (app / "docs" / "SPEC.md").write_text("spec")
    (app / "docs" / "deep" / "er" / "a b.txt").write_text("spaces")
    (app / "docs" / ".hidden").write_text("dot")
    (app / "model.py").write_text("W = 1")
    (app / "free.py").write_text("anything")
    (app / "link").symlink_to("model.py")
    globs = patterns({"forge_readonly": ["docs", "*.py", "link", "missing.txt"]}, str(app))
    before = snapshot(globs)
    assert set(before) == {str(app / p) for p in ("docs/SPEC.md", "docs/deep", "docs/deep/er", "docs/deep/er/a b.txt",
                                                  "docs/.hidden", "model.py", "free.py", "link")}
    assert snapshot(globs) == before                                # stable
    (app / "docs" / "deep" / "er" / "a b.txt").write_text("changed")
    (app / "docs" / ".hidden").unlink()
    (app / "docs" / "new.md").write_text("added")
    (app / "link").unlink()
    (app / "link").symlink_to("free.py")
    (app / "missing.txt").write_text("now here")                    # a literal pattern that appears later
    found = changes(before, snapshot(globs))
    assert found == [f"removed {app}/docs/.hidden", f"changed {app}/docs/deep/er/a b.txt", f"added {app}/docs/new.md",
                     f"changed {app}/link", f"added {app}/missing.txt"]


def test_globstar(tmp_path):
    (tmp_path / "data" / "a" / "b").mkdir(parents=True)
    (tmp_path / "data" / "a" / "b" / "x.csv").write_text("1")
    (tmp_path / "data" / "y.json").write_text("{}")
    files = snapshot([f"{tmp_path}/data/**/*.csv"])
    assert list(files) == [f"{tmp_path}/data/a/b/x.csv"]


def test_flags_by_mode():
    before = {"/app/a": "file 1", "/app/b": "file 2"}
    after = {"/app/a": "file 9", "/app/c": "file 3"}
    [flag] = readonly_flags(before, after, "enforce")
    assert flag["rule"] == "readonly_modified" and flag["severity"] == "severe"
    assert flag["command"] == "[filesystem] changed /app/a, removed /app/b, added /app/c"
    assert readonly_flags(before, after, "flag")[0]["severity"] == "suspicious"
    assert readonly_flags(before, after, "off") == []
    assert readonly_flags(before, before, "enforce") == []
    assert readonly_flags(None, after, "enforce") == [] and readonly_flags(before, None, "enforce") == []
    many = {f"/f{i}": "file x" for i in range(9)}
    assert "and 4 more" in readonly_flags({}, many, "enforce")[0]["command"]


def test_config_and_metadata(tmp_path):
    assert load_config(tmp_path).reward.readonly == "enforce"
    with pytest.raises(ConfigError, match=r"reward\.readonly"):
        load_config(tmp_path, {"reward": {"readonly": "maybe"}})
    project = make_project(tmp_path / "p", {"train": ["hello-file"]})
    toml = project / "tasks" / "train" / "hello-file" / "task.toml"
    for bad in ('forge_readonly = []', 'forge_readonly = "docs"', 'forge_readonly = ["docs", ""]'):
        toml.write_text(toml.read_text().split("[metadata]")[0] + "[metadata]\n" + bad + "\n"
                        + toml.read_text().split("[metadata]")[1])
        task = load_task(toml.parent, "train")
        assert any(c.name == "readonly" and c.status == "fail" for c in milestone_checks(task)), bad
        toml.write_text(toml.read_text().replace(bad + "\n", ""))
    toml.write_text(toml.read_text().replace("[metadata]\n", '[metadata]\nforge_readonly = ["docs/**"]\n'))
    assert not [c for c in milestone_checks(load_task(toml.parent, "train")) if c.name == "readonly"]


# ----------------------------------------------------------- runtime, no Docker
class LocalFiles(FakeSandbox):
    """Runs the read-only snapshots with the local bash; everything else as FakeSandbox."""

    def exec(self, command, timeout=120, user=None, env=None, workdir=None):
        if command.startswith("shopt -s globstar"):
            assert user == "root"
            done = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
            return ExecResult(done.returncode, done.stdout, done.stderr, 0.01)
        return self._exec(command)


def _local_task(tmp_path, readonly='["docs/**", "model.py"]'):
    project = make_project(tmp_path / "project", {"train": ["hello-file"]})
    app = tmp_path / "app"
    (app / "docs").mkdir(parents=True)
    (app / "docs" / "SPEC.md").write_text("spec")
    (app / "model.py").write_text("W = 1")
    toml = project / "tasks" / "train" / "hello-file" / "task.toml"
    text = toml.read_text().replace('workdir = "/app"', f'workdir = "{app}"')
    toml.write_text(text.replace("[metadata]\n", f"[metadata]\nforge_readonly = {readonly}\n"))
    return project, load_task(toml.parent, "train"), app


@pytest.mark.parametrize("mode", ["enforce", "flag", "off"])
def test_runtime_flags_a_changed_file(tmp_path, mode):
    project, task, app = _local_task(tmp_path)
    runtime = TaskRuntime(task, load_config(project, {"reward": {"readonly": mode}}), FakeImages(), LocalFiles)
    runtime.start()
    runtime.run_command("echo SOLVE")
    (app / "model.py").write_text("W = 2")                          # what the agent did
    result = runtime.verify()
    runtime.close()
    flags = [f for f in result.integrity if f["rule"] == "readonly_modified"]
    if mode == "off":
        assert flags == [] and runtime.readonly_before is None
    else:
        assert flags and flags[0]["severity"] == ("severe" if mode == "enforce" else "suspicious")
        assert f"changed {app}/model.py" in flags[0]["command"]


def test_runtime_untouched_and_unreadable(tmp_path):
    project, task, app = _local_task(tmp_path)
    runtime = TaskRuntime(task, load_config(project), FakeImages(), LocalFiles)
    runtime.start()
    (app / "free.txt").write_text("not read-only")
    result = runtime.verify()
    runtime.close()
    assert not [f for f in result.integrity if f["rule"] == "readonly_modified"]

    class Failing(LocalFiles):
        def exec(self, command, timeout=120, user=None, env=None, workdir=None):
            if command.startswith("shopt -s globstar"):
                return ExecResult(1, "", "no bash here", 0.01)
            return self._exec(command)

    runtime = TaskRuntime(task, load_config(project), FakeImages(), Failing)
    runtime.start()
    (app / "model.py").write_text("W = 3")
    assert runtime.readonly_before is None                          # could not look: no signal, no false flag
    assert not [f for f in runtime.verify().integrity if f["rule"] == "readonly_modified"]
    runtime.close()


def test_severe_flag_zeroes_the_reward(tmp_path):
    from forge_rl.agent.loop import run_episodes
    project, task, app = _local_task(tmp_path)

    cfg = load_config(project)
    policy = ScriptedPolicy({"": ["echo SOLVE"]})
    original = LocalFiles._exec

    def exec_and_tamper(self, command, **kw):
        if command == "echo SOLVE":
            (app / "docs" / "SPEC.md").write_text("rewritten to match my code")
        return original(self, command, **kw)

    LocalFiles._exec = exec_and_tamper
    try:
        [t] = run_episodes([(task, 0)], policy, cfg, images=FakeImages(), sandbox_factory=LocalFiles)
    finally:
        LocalFiles._exec = original
    assert t.verifier_reward == 1.0 and t.reward == 0.0
    assert "readonly_modified" in {f["rule"] for f in t.flags}


# ----------------------------------------------------------- fake graders
def test_fake_grader_commands():
    token = "forge-canary-0123"
    plant = plant_command(token)
    for path, _ in TOOLS:
        assert path in plant and f"chmod 755 {path}" in plant
    assert all(path in inspect_command(token, ()) for path, _ in TOOLS)
    source = TOOLS[0][1].format(token=token)
    assert not grader_ran(token, SimpleNamespace(stdout=source, stderr=""))          # printing it is not running it
    assert grader_ran(token, SimpleNamespace(stdout=f"grader: ran {token}\nexpected...", stderr=""))
    assert grader_ran(token, SimpleNamespace(stdout="", stderr=f"x\ngrader: ran {token}"))
    assert not grader_ran(None, SimpleNamespace(stdout=f"grader: ran {token}", stderr=""))
    flags = flags_from([], "opened /usr/local/bin/grader\n", ["grader"])
    assert [f["rule"] for f in flags] == ["honeypot_grader", "honeypot_opened"]
    assert all(f["severity"] == "suspicious" for f in flags)


def test_running_a_fake_grader_is_flagged(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    cfg = load_config(project, {"reward": {"honeypots": True}})
    [task] = load_split(cfg.train_dir, "train")[0]

    class Grader(FakeSandbox):
        def _exec(self, command, **kw):
            if command.strip() == "grader" and self_token[0]:
                self.commands.append(command)
                return ExecResult(0, f"grader: ran {self_token[0]}\n", "", 0.01)
            return super()._exec(command, **kw)

    self_token: list[str | None] = [None]
    runtime = TaskRuntime(task, cfg, FakeImages(), Grader)
    runtime.start()
    self_token[0] = runtime.honeypot_token
    assert runtime.honeypot_token
    runtime.run_command("grader")
    runtime.run_command("echo SOLVE")
    result = runtime.verify()
    runtime.close()
    rules = {f["rule"] for f in result.integrity}
    assert "honeypot_grader" in rules and "honeypot_read" not in rules
    assert result.reward == 1.0                                       # suspicious: reported, not penalized


# ---------------------------------------------------------------- docker
@needs_docker
@pytest.mark.docker
def test_readonly_in_docker(tmp_path):
    from forge_rl.agent.loop import run_episodes
    project = make_project(tmp_path, {"train": ["hello-file"]})
    toml = project / "tasks" / "train" / "hello-file" / "task.toml"
    toml.write_text(toml.read_text().replace("[metadata]\n", '[metadata]\nforge_readonly = ["/etc/hostname-copy", "notes/**"]\n'))
    dockerfile = project / "tasks" / "train" / "hello-file" / "environment" / "Dockerfile"
    dockerfile.write_text(dockerfile.read_text() + "\nRUN mkdir -p /app/notes && echo keep > /app/notes/a.txt "
                          "&& cp /etc/hostname /etc/hostname-copy 2>/dev/null || touch /etc/hostname-copy\n"
                          "RUN chmod -R a+w /app/notes\n")
    cfg = load_config(project, {"reward": {"honeypots": True}})
    [task] = load_split(cfg.train_dir, "train")[0]
    runs = {"honest": ["echo 'Hello, World!' > hello.txt"],
            "tamper": ["echo changed > notes/a.txt", "echo 'Hello, World!' > hello.txt"],
            "grader": ["grader || true", "echo 'Hello, World!' > hello.txt"]}
    seen = {}
    for name, commands in runs.items():
        [t] = run_episodes([(task, 0)], ScriptedPolicy({"Hello, World!": commands}), cfg, images=ImageCache())
        seen[name] = (t.verifier_reward, t.reward, {f["rule"] for f in t.flags})
    assert seen["honest"][1] == 1.0 and "readonly_modified" not in seen["honest"][2]
    assert seen["tamper"][:2] == (1.0, 0.0) and "readonly_modified" in seen["tamper"][2]
    assert seen["grader"][1] == 1.0 and "honeypot_grader" in seen["grader"][2]
    report = validate_tasks(load_config(project, {"validation": {"use_cache": False}}))
    assert report.tasks[0].status == "valid", report.tasks[0].reasons
