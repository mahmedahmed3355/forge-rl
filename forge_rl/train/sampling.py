"""Balanced task sampling for GRPO (`train.sampling: balanced`).

Generated training tasks outnumber the tasks they come from: one task with five milestones has four
variants, and its 20 mutants make 20 bug-fix tasks. Drawn uniformly, 11 tasks with their bug-fix tasks
would spend nine steps in ten on bug-fix tasks, and most of them on the few tasks with the most mutants.

Balanced sampling draws by *family* (a task and everything forge generated from it) instead:

* every family gets the same weight, however many tasks it has;
* inside a family the weight is split between the kinds by `train.sampling_shares` (by default the
  original task 1/2, its variants 1/4, its bug-fix tasks 1/4), and evenly inside a kind;
* a kind a family does not have gives its share to the kinds it has, so a family without generated tasks
  keeps its whole weight on the original.

With no generated tasks every family is one task and this is uniform sampling. The learnability
curriculum (`train.curriculum: learnability`) multiplies these weights by its own.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from ..tasks.model import Task

KINDS = ("original", "variant", "bugfix")
DEFAULT_SHARES = {"original": 0.5, "variant": 0.25, "bugfix": 0.25}


def kind_of(task: Task) -> str:
    if task.broken_milestones or task.metadata.get("forge_bugfix_of"):
        return "bugfix"
    if task.start_milestone or task.metadata.get("forge_variant_of"):
        return "variant"
    return "original"


def family_of(task: Task) -> str:
    """The id of the task this one was generated from (its own id for an original task)."""
    for key in ("forge_bugfix_of", "forge_variant_of"):
        value = task.metadata.get(key)
        if isinstance(value, str) and value:
            return value
    return task.id


def balanced_weights(tasks: list[Task], shares: dict[str, float] | None = None) -> dict[str, float]:
    """A weight per task id; every family's weights add up to 1 (0 for a family whose kinds all have share 0)."""
    shares = {**DEFAULT_SHARES, **(shares or {})}
    families: dict[str, list[Task]] = defaultdict(list)
    for task in tasks:
        families[family_of(task)].append(task)
    weights: dict[str, float] = {}
    for members in families.values():
        counts = Counter(kind_of(t) for t in members)
        total = sum(shares[k] for k in counts)
        for task in members:
            kind = kind_of(task)
            weights[task.id] = shares[kind] / total / counts[kind] if total > 0 else 0.0
    return weights


def describe(tasks: list[Task], weights: dict[str, float]) -> dict[str, Any]:
    """What a run will see: families, tasks per kind and the share of draws each kind gets."""
    total = sum(weights.values()) or 1.0
    by_kind = Counter(kind_of(t) for t in tasks)
    share: dict[str, float] = defaultdict(float)
    for task in tasks:
        share[kind_of(task)] += weights.get(task.id, 0.0) / total
    return {"families": len({family_of(t) for t in tasks}),
            "tasks": {k: by_kind[k] for k in KINDS if by_kind[k]},
            "share": {k: round(share[k], 4) for k in KINDS if by_kind[k]}}


class StaticWeights:
    """Fixed weights in the shape CurriculumSampler reads (weights(), min_weight)."""

    def __init__(self, weights: dict[str, float]):
        self._weights = dict(weights)
        self.min_weight = 0.0

    def weights(self) -> dict[str, float]:
        return dict(self._weights)
