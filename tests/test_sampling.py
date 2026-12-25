"""Balanced task sampling: every family (a task and what forge generated from it) weighs the same."""
from __future__ import annotations

from collections import Counter

import pytest

from forge_rl.config import ConfigError, load_config
from forge_rl.train.curriculum import Curriculum, CurriculumSampler
from forge_rl.train.sampling import StaticWeights, balanced_weights, describe, family_of, kind_of

from .test_milestones import make_task


def family(root, name, variants=0, bugfixes=0):
    tasks = [make_task(root, name)]
    for milestone in ["cache", "deploy"][:variants]:
        tasks.append(make_task(root, f"{name}@{milestone}", {"forge_variant_of": name,
                                                             "forge_start_milestone": milestone}))
    for i in range(bugfixes):
        tasks.append(make_task(root, f"{name}~bug{i}", {"forge_bugfix_of": name, "forge_mutant": f"bug{i}",
                                                        "forge_broken_milestones": ["cache"]}))
    return tasks


def test_kinds_and_families(tmp_path):
    original, variant, bug = family(tmp_path, "orders", 1, 1)
    assert [kind_of(t) for t in (original, variant, bug)] == ["original", "variant", "bugfix"]
    assert {family_of(t) for t in (original, variant, bug)} == {"orders"}


def test_balanced_weights(tmp_path):
    big = family(tmp_path, "big", variants=2, bugfixes=20)
    small = family(tmp_path, "small")                       # no generated tasks
    only_bugs = family(tmp_path, "bugs", bugfixes=4)
    tasks = big + small + only_bugs
    weights = balanced_weights(tasks)
    per_family = Counter()
    for task in tasks:
        per_family[family_of(task)] += weights[task.id]
    assert per_family == pytest.approx({"big": 1.0, "small": 1.0, "bugs": 1.0})
    assert weights["big"] == pytest.approx(0.5)
    assert weights["big@cache"] == pytest.approx(0.25 / 2)
    assert weights["big~bug0"] == pytest.approx(0.25 / 20)
    assert weights["small"] == pytest.approx(1.0)
    assert weights["bugs"] == pytest.approx(0.5 / 0.75) and weights["bugs~bug0"] == pytest.approx(0.25 / 0.75 / 4)
    seen = describe(tasks, weights)
    assert seen["families"] == 3 and seen["tasks"] == {"original": 3, "variant": 2, "bugfix": 24}
    assert seen["share"]["bugfix"] == pytest.approx((0.25 + 0.25 / 0.75) / 3, abs=1e-3)   # not 24/29

    no_bugs = balanced_weights(tasks, {"bugfix": 0})
    assert no_bugs["big~bug0"] == 0 and no_bugs["big"] == pytest.approx(0.5 / 0.75)
    assert no_bugs["bugs"] == pytest.approx(1.0)


def test_sampler_follows_the_weights(tmp_path):
    pytest.importorskip("torch")                         # the sampler draws with torch (the train extra)
    tasks = family(tmp_path, "big", bugfixes=20) + family(tmp_path, "small")
    weights = balanced_weights(tasks)
    rows = [t.id for t in tasks]
    sampler = CurriculumSampler(rows, StaticWeights(weights), mini_repeat_count=1, batch_size=1, seed=1)
    draws = Counter()
    for _ in range(400):
        draws.update(rows[i] for i in sampler)
    total = sum(draws.values())
    bug_share = sum(v for k, v in draws.items() if "~" in k) / total
    assert 0.12 < bug_share < 0.22                        # 1/3 of the big family = 1/6, not 20/22
    assert 0.40 < draws["small"] / total < 0.60           # the small family gets half of the draws


def test_curriculum_multiplies_the_base(tmp_path):
    curriculum = Curriculum(["a", "b"], {"a": 0.5, "b": 0.5}, base={"a": 1.0, "b": 0.1})
    assert curriculum.weight("a") == pytest.approx(10 * curriculum.weight("b"))
    assert Curriculum(["a"], {"a": 0.5}).weight("a") == pytest.approx(1.0)


def test_config(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.train.sampling == "balanced" and cfg.train.sampling_shares["original"] == 0.5
    for bad in ({"sampling": "random"}, {"sampling_shares": {"other": 1}}, {"sampling_shares": {"bugfix": -1}},
                {"sampling_shares": {"original": 0, "variant": 0, "bugfix": 0}}):
        with pytest.raises(ConfigError):
            load_config(tmp_path, {"train": bad})
