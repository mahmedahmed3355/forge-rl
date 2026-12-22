"""The services the commands share: tasks, runs, trained models and policy selection (no GPU, no Docker)."""
from __future__ import annotations

import json

import pytest

from forge_rl import services
from forge_rl.config import load_config
from forge_rl.pipeline import Run
from forge_rl.services import ServiceError

from .helpers import make_project


@pytest.fixture
def cfg(tmp_path):
    project = make_project(tmp_path)
    (project / "forge.yaml").write_text("model:\n  name: base/model\n", encoding="utf-8")
    return load_config(project)


def test_tasks(cfg):
    train, test = services.load_tasks(cfg, "train"), services.load_tasks(cfg, "test")
    assert train and test and {t.split for t in train} == {"train"}
    assert len(services.load_tasks(cfg)) == len(train) + len(test)
    assert [t.id for t in services.load_tasks(cfg, only=[train[0].id])] == [train[0].id]
    assert services.find_task(cfg, test[0].id).split == "test"
    with pytest.raises(ServiceError, match="not found in tasks/train"):
        services.find_task(cfg, test[0].id, "train")
    with pytest.raises(ServiceError, match="train or test"):
        services.load_tasks(cfg, "dev")
    assert set(services.task_hashes(cfg)) == {t.id for t in train + test}


def test_usable_tasks_need_validation(cfg):
    with pytest.raises(ServiceError, match="forge validate"):
        services.usable_tasks(cfg, "test")
    assert services.usable_tasks(cfg, "test", skip_validation=True)


def _run(cfg, name="r1", adapter=None):
    the_run = Run.create(cfg, name)
    if adapter is not None:
        the_run.state["adapter"] = str(adapter)
        the_run.save()
    return the_run


def test_runs_and_trained_models(cfg, tmp_path):
    with pytest.raises(ServiceError, match="no runs"):
        services.open_run(tmp_path)
    plain = _run(cfg, "plain")
    with pytest.raises(ServiceError, match="no trained adapter"):
        services.trained_model(plain)
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
    trained = _run(cfg, "trained", lora)
    assert services.open_run(tmp_path, "trained").name == "trained"
    assert services.trained_model(trained) == ("base/model", str(lora))
    assert services.trained_model(trained, for_serving=True) == ("base/model", str(lora))
    full = tmp_path / "full"                                   # a full fine-tune: the checkpoint is the model
    full.mkdir()
    assert services.trained_model(_run(cfg, "full", full), for_serving=True) == (str(full), None)
    exported = trained.dir / "model"                           # forge export already merged it
    exported.mkdir()
    (exported / "config.json").write_text(json.dumps({}), encoding="utf-8")
    assert services.trained_model(trained, for_serving=True) == (str(exported), None)
    assert services.run_dirs(cfg, ["trained", str(plain.dir)]) == [trained.dir, plain.dir]
    with pytest.raises(ServiceError, match="run not found"):
        services.run_dirs(cfg, ["nope"])
    with pytest.raises(ServiceError, match="adapter not found"):
        services.export_adapter(trained)


@pytest.fixture
def made(monkeypatch):
    """Record which policy factory select_policy calls, and with what."""
    from forge_rl.agent import policies
    calls = []

    class Fake:
        temperature = 0.0

    def factory(kind):
        def make(cfg, *args, **kwargs):
            calls.append((kind, args, kwargs))
            return None if kind == "teacher" and not cfg.warmup.teacher.base_url else Fake()
        return make
    for kind in ("local", "endpoint", "teacher"):
        monkeypatch.setattr(policies, f"make_{kind}_policy", factory(kind))
    return calls


def test_select_policy(cfg, tmp_path, made):
    policy, source = services.select_policy(cfg, endpoint="http://x/v1", endpoint_model="m", temperature=0.7)
    assert source == "teacher" and made[-1][0] == "endpoint" and policy.temperature == 0.7
    with pytest.raises(ServiceError, match="--endpoint-model"):
        services.select_policy(cfg, endpoint="http://x/v1")
    with pytest.raises(ServiceError, match=r"warmup\.teacher"):
        services.select_policy(cfg, teacher=True)

    assert services.select_policy(cfg)[1] == "self"
    assert made[-1] == ("local", ("base/model", None), {"backend": cfg.eval.backend})
    cfg.model.adapter = "my/adapter"                           # model.adapter goes with model.name only
    services.select_policy(cfg)
    assert made[-1][1] == ("base/model", "my/adapter")
    services.select_policy(cfg, model="other/model", temperature=0.2)
    assert made[-1] == ("local", ("other/model", None), {"backend": cfg.eval.backend, "temperature": 0.2})
    services.select_policy(cfg, model="other/model", adapter="a2")
    assert made[-1][1] == ("other/model", "a2")

    lora = tmp_path / "lora"
    lora.mkdir()
    _run(cfg, "trained", lora)
    services.select_policy(cfg, project=tmp_path, run="trained")
    assert made[-1][1] == ("base/model", str(lora))
