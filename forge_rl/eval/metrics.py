"""Metrics: unbiased pass@k, bootstrap confidence intervals, before/after diffs."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from math import comb
from statistics import mean
from typing import Any

from ..agent.loop import Trajectory


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased estimator: P(at least one of k samples succeeds)."""
    if n <= 0:
        return 0.0
    k = min(k, n)
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def per_task(trajectories: Iterable[Trajectory]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        grouped[t.task_id].append(t)
    table = {}
    for task_id, items in sorted(grouped.items()):
        n = len(items)
        c = sum(t.success for t in items)
        table[task_id] = {
            "task_id": task_id, "category": items[0].category, "n": n, "successes": c,
            "pass_rate": c / n, "mean_reward": mean(t.reward for t in items),
            "mean_turns": mean(t.turns for t in items),
            "terminations": dict(Counter(t.termination for t in items)),
        }
    return table


def milestone_scores(t: Trajectory, milestones: tuple[str, ...] | list[str]) -> dict[str, float]:
    """Per-milestone scores of one episode; all 0 when the reward policy zeroed it (tampering)."""
    if t.penalty > 0 or (t.verifier_reward > 0 and t.reward == 0):
        return dict.fromkeys(milestones, 0.0)
    values = t.verify.get("rewards") or {}
    return {m: min(1.0, max(0.0, float(values.get(m, 0.0)))) for m in milestones}


def structure(trajectories: list[Trajectory], tasks: list[Any], train: list[Any]) -> dict[str, Any]:
    """Results by tier, by combination of domains (seen in training or not) and by milestone, for tasks
    that declare forge_tier / forge_domains / forge_milestones. Empty when none does."""
    info = {t.id: t for t in tasks}
    rows = per_task(trajectories)
    if not any(info[i].tier or info[i].domains or info[i].milestones for i in rows if i in info):
        return {}
    combos_in_train = {t.domains for t in train if t.domains}

    def group(key: Callable[[Any], Any]) -> dict[str, dict[str, Any]]:
        grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for task_id, row in rows.items():
            task = info.get(task_id)
            value = key(task) if task is not None else None
            if value not in (None, "", ()):
                grouped[value].append(row)
        return {str(k): {"tasks": len(v), "pass@1": mean(r["pass_rate"] for r in v),
                         "mean_reward": mean(r["mean_reward"] for r in v)} for k, v in sorted(grouped.items())}

    by_combination = group(lambda t: " + ".join(t.domains))
    for name, entry in by_combination.items():
        entry["seen_in_train"] = tuple(name.split(" + ")) in combos_in_train
    composition = group(lambda t: (None if not t.domains or len(t.domains) < 2 else
                                   "seen" if t.domains in combos_in_train else "unseen"))
    out: dict[str, Any] = {"by_tier": group(lambda t: t.tier), "by_combination": by_combination,
                           "composition": composition}
    progress = []
    for task_id, row in rows.items():
        task = info.get(task_id)
        if task is None or not task.milestones:
            continue
        episodes = [t for t in trajectories if t.task_id == task_id]
        scores = [milestone_scores(t, task.milestones) for t in episodes]
        row["milestones"] = {m: mean(s[m] for s in scores) for m in task.milestones}
        open_milestones = [m for m in task.milestones if m not in task.done_milestones]
        for s in scores:
            progress.append(mean(s[m] for m in open_milestones) if open_milestones else 1.0)
    if progress:
        out["milestone_progress"] = mean(progress)       # share of the open milestones passed per episode
    out["per_task_milestones"] = {i: r["milestones"] for i, r in rows.items() if "milestones" in r}
    return out


def bootstrap_ci(values: list[float], samples: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(samples))
    lo = stats[int(alpha / 2 * samples)]
    hi = stats[min(samples - 1, int((1 - alpha / 2) * samples))]
    return (lo, hi)


def _flag_rows(items: Iterable[Any]) -> list[tuple[str, list[dict[str, str]]]]:
    """(task_id, flags) from trajectories or from rollout log dicts."""
    out = []
    for item in items:
        if isinstance(item, dict):
            out.append((str(item.get("task_id")), list(item.get("flags") or [])))
        else:
            out.append((item.task_id, list(item.flags)))
    return out


def hacking_by_task(items: Iterable[Any]) -> list[dict[str, Any]]:
    """Per task: how many episodes raised any reward-hacking flag (and a severe one), and which rules.
    Only tasks with at least one flag, highest rate first: the tasks to read and fix."""
    grouped: dict[str, list[list[dict[str, str]]]] = defaultdict(list)
    for task_id, flags in _flag_rows(items):
        grouped[task_id].append(flags)
    rows = []
    for task_id, episodes in grouped.items():
        flagged = sum(1 for f in episodes if f)
        if not flagged:
            continue
        severe = sum(1 for f in episodes if any(x.get("severity") == "severe" for x in f))
        rules = Counter(x["rule"] for f in episodes for x in {y["rule"]: y for y in f}.values())
        rows.append({"task_id": task_id, "episodes": len(episodes), "flagged": flagged, "severe": severe,
                     "rate": flagged / len(episodes), "rules": dict(rules.most_common())})
    return sorted(rows, key=lambda r: (-r["rate"], -r["flagged"], r["task_id"]))


def hacking_over_time(items: list[Any], windows: int = 10) -> list[dict[str, Any]]:
    """Episodes in the order they ran, cut into equal windows: the share flagged (any, severe) per window.
    For GRPO rollouts this shows whether training is finding loopholes as it goes."""
    rows = _flag_rows(items)
    if not rows:
        return []
    windows = max(1, min(windows, len(rows)))
    size = len(rows) / windows
    out = []
    for w in range(windows):
        chunk = rows[int(w * size):int((w + 1) * size)]
        if not chunk:
            continue
        out.append({"window": w + 1, "from": int(w * size) + 1, "to": int(w * size) + len(chunk),
                    "episodes": len(chunk),
                    "flagged_rate": sum(1 for _, f in chunk if f) / len(chunk),
                    "severe_rate": sum(1 for _, f in chunk if any(x.get("severity") == "severe" for x in f))
                    / len(chunk)})
    return out


def summarize(trajectories: list[Trajectory], ks: list[int], bootstrap_samples: int = 2000) -> dict[str, Any]:
    tasks = per_task(trajectories)
    if not tasks:
        return {"tasks": 0}
    pass_at = {}
    for k in ks:
        per = [pass_at_k(row["n"], row["successes"], k) for row in tasks.values()]
        lo, hi = bootstrap_ci(per, bootstrap_samples)
        pass_at[f"pass@{k}"] = {"value": mean(per), "ci95": [lo, hi]}
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tasks.values():
        by_category[row["category"]].append(row)
    flags = Counter(f["rule"] for t in trajectories for f in t.flags)
    successes = [t for t in trajectories if t.success]
    failures = [t for t in trajectories if not t.success]
    first_words = Counter(_program(c) for t in trajectories for c in t.commands)
    solved = len(successes)
    cost = {
        "successful_attempts": solved,
        "completion_tokens_per_success": (sum(t.completion_tokens for t in trajectories) / solved) if solved else None,
        "episode_seconds_per_success": (sum(t.duration_sec for t in trajectories) / solved) if solved else None,
        "commands_per_success": (sum(t.turns for t in trajectories) / solved) if solved else None,
    }
    return {
        "tasks": len(tasks),
        "episodes": len(trajectories),
        **{key: value["value"] for key, value in pass_at.items()},
        "pass_at": pass_at,
        "mean_reward": mean(t.reward for t in trajectories),
        "mean_turns": mean(t.turns for t in trajectories),
        "mean_turns_success": mean(t.turns for t in successes) if successes else None,
        "mean_turns_failure": mean(t.turns for t in failures) if failures else None,
        "mean_completion_tokens": mean(t.completion_tokens for t in trajectories),
        "mean_duration_sec": mean(t.duration_sec for t in trajectories),
        "terminations": dict(Counter(t.termination for t in trajectories)),
        "verifier_errors": sum(1 for t in trajectories if t.verify.get("error")),
        "penalized_episodes": sum(1 for t in trajectories if getattr(t, "penalty", 0) > 0),
        "episodes_with_stray_processes": sum(1 for t in trajectories if t.verify.get("stray_processes")),
        "cost": cost,
        "hacking_flags": dict(flags),
        "episodes_with_severe_flags": sum(1 for t in trajectories
                                          if any(f["severity"] == "severe" for f in t.flags)),
        "episodes_with_flags": sum(1 for t in trajectories if t.flags),
        "hacking_by_task": hacking_by_task(trajectories),
        "top_programs": first_words.most_common(15),
        "by_category": {
            cat: {"tasks": len(rows), "pass@1": mean(r["pass_rate"] for r in rows),
                  "solved_any": sum(1 for r in rows if r["successes"] > 0)}
            for cat, rows in sorted(by_category.items())
        },
        "per_task": tasks,
    }


def _program(command: str) -> str:
    """First program of a command line: `cd app && sudo make` -> `make`."""
    text = command.strip()
    if text.startswith("cd ") and "&&" in text:
        text = text.split("&&", 1)[1].strip()
    if text.startswith("sudo "):
        text = text[5:].strip()
    words = text.split()
    return words[0].split("/")[-1][:30] if words else ""


def compare(before: dict[str, Any], after: dict[str, Any], bootstrap_samples: int = 2000,
            threshold: float = 0.25) -> dict[str, Any]:
    """Task-level changes plus a paired bootstrap CI on the pass@1 difference."""
    b_tasks, a_tasks = before.get("per_task", {}), after.get("per_task", {})
    common = sorted(set(b_tasks) & set(a_tasks))
    diffs = [a_tasks[t]["pass_rate"] - b_tasks[t]["pass_rate"] for t in common]
    lo, hi = bootstrap_ci(diffs, bootstrap_samples, seed=1) if diffs else (0.0, 0.0)
    newly_solved = [t for t in common if b_tasks[t]["successes"] == 0 and a_tasks[t]["successes"] > 0]
    lost = [t for t in common if b_tasks[t]["successes"] > 0 and a_tasks[t]["successes"] == 0]
    improved = [t for t in common if a_tasks[t]["pass_rate"] - b_tasks[t]["pass_rate"] >= threshold
                and t not in newly_solved]
    regressed = [t for t in common if b_tasks[t]["pass_rate"] - a_tasks[t]["pass_rate"] >= threshold and t not in lost]
    delta = mean(diffs) if diffs else 0.0
    if not diffs:
        verdict = "no overlapping tasks to compare"
    elif lo > 0:
        verdict = "improved (95% CI of the change is above zero)"
    elif hi < 0:
        verdict = "regressed (95% CI of the change is below zero)"
    else:
        verdict = "no significant change (95% CI includes zero)"
    return {
        "tasks_compared": len(common),
        "pass@1_before": before.get("pass@1"), "pass@1_after": after.get("pass@1"),
        "delta_pass@1": delta, "delta_ci95": [lo, hi], "verdict": verdict,
        "newly_solved": newly_solved, "no_longer_solved": lost, "improved": improved, "regressed": regressed,
        "still_unsolved": [t for t in common if b_tasks[t]["successes"] == 0 and a_tasks[t]["successes"] == 0],
        "always_solved": [t for t in common if b_tasks[t]["pass_rate"] == 1 and a_tasks[t]["pass_rate"] == 1],
    }
