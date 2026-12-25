"""The compositional split: test tasks combine domains in ways training never does.

Tasks declare their domains in `[metadata] forge_domains`. Two rules make the test set measure whether an
agent can combine skills it learned separately:

1. a test task's combination of domains appears in no training task;
2. every domain of a test task appears in training (alone or in other combinations).

Tasks without forge_domains are left out of both rules.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from .model import Task


def combination(task: Task) -> str:
    return " + ".join(task.domains)


def split_issues(train: list[Task], test: list[Task]) -> list[str]:
    combos = {t.domains for t in train if t.domains}
    domains = {d for t in train for d in t.domains}
    issues = []
    for task in test:
        if not task.domains:
            continue
        if len(task.domains) > 1 and task.domains in combos:
            issues.append(f"test/{task.id}: {combination(task)} is also a training combination, so it does not "
                          "measure composition")
        missing = [d for d in task.domains if d not in domains]
        if missing:
            issues.append(f"test/{task.id}: domain(s) {', '.join(missing)} never appear in training")
    return issues


def seen_combination(task: Task, train: list[Task]) -> bool | None:
    """Whether training contains this task's combination of domains (None: the task declares none)."""
    if not task.domains:
        return None
    return task.domains in {t.domains for t in train}


def describe(tasks: list[Task]) -> dict[str, Any]:
    return {
        "tiers": {str(k): v for k, v in sorted(Counter(t.tier for t in tasks if t.tier).items())},
        "domain_combinations": dict(Counter(combination(t) for t in tasks if t.domains).most_common()),
        "with_milestones": sum(1 for t in tasks if t.milestones),
        "variants": sum(1 for t in tasks if t.start_milestone),
        "bugfixes": sum(1 for t in tasks if t.broken_milestones),
    }
