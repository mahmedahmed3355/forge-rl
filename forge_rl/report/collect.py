"""Gather everything a run report shows from a run folder into one dict (no rendering here)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from ..agent.loop import read_jsonl
from ..eval.failures import failure_summary
from ..eval.metrics import compare, hacking_by_task, hacking_over_time

TRAIN_KEYS = [
    ("reward", "Mean rollout reward", False),
    ("reward_std", "Reward spread within a step (std)", False),
    ("frac_reward_zero_std", "Groups with no learning signal (all rollouts scored the same)", True),
    ("kl", "KL divergence from the starting policy (needs train.beta > 0)", False),
    ("entropy", "Policy entropy", False),
    ("grad_norm", "Gradient norm", False),
    ("completions/mean_length", "Tokens per episode", False),
    ("tools/call_frequency", "Tool calls per episode", False),
]
DIAG_KEYS = [
    ("tokens_per_sec", "Training throughput (tokens / second)", False),
    ("gpu_peak_memory_gb", "Peak GPU memory (GB)", False),
]



def _display_model(state: dict[str, Any]) -> str | None:
    base = state.get("base_model") or state.get("model")
    adapter = state.get("start_adapter")
    return f"{base} + adapter {adapter}" if adapter else base

def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _log_history(run_dir: Path) -> list[dict[str, Any]]:
    history = _read_json(run_dir / "grpo" / "log_history.json")
    if history:
        return history
    checkpoints = sorted((run_dir / "grpo").glob("checkpoint-*/trainer_state.json"),
                         key=lambda p: int(p.parent.name.split("-")[-1]))
    if checkpoints:
        state = _read_json(checkpoints[-1]) or {}
        return state.get("log_history", [])
    return []


def _series(history: list[dict[str, Any]], key: str) -> list[tuple[float, float]]:
    return [(float(e["step"]), float(e[key])) for e in history
            if key in e and "step" in e and isinstance(e[key], (int, float))]


def _evals(run_dir: Path) -> list[dict[str, Any]]:
    items = []
    for path in (run_dir / "eval").glob("*.json"):
        data = _read_json(path)
        if isinstance(data, dict) and "pass@1" in data:
            items.append(data)
    def order(item: dict[str, Any]) -> tuple[int, float]:
        if item.get("label") == "baseline":
            return (0, 0)
        if item.get("label") == "warmup":
            return (0, 1)
        if item.get("label") == "final":
            return (2, 0)
        return (1, float(item.get("step") or 0))
    return sorted(items, key=order)


def _final_trajectories_path(run_dir: Path) -> Path:
    after_path = run_dir / "eval" / "final.trajectories.jsonl"
    if not after_path.is_file():
        candidates = sorted((run_dir / "eval").glob("step-*.trajectories.jsonl"),
                            key=lambda p: int(p.name.split(".")[0].split("-")[-1]))
        after_path = candidates[-1] if candidates else after_path
    return after_path


def _failures(run_dir: Path) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    for label, path in (("baseline", run_dir / "eval" / "baseline.trajectories.jsonl"),
                        ("final", _final_trajectories_path(run_dir))):
        trajectories = read_jsonl(path)
        if trajectories:
            out[label] = failure_summary(trajectories)
    return out or None


def _example(run_dir: Path, task_id: str) -> dict[str, Any] | None:
    before = read_jsonl(run_dir / "eval" / "baseline.trajectories.jsonl")
    after = read_jsonl(_final_trajectories_path(run_dir))
    b = [t for t in before if t.task_id == task_id]
    a = [t for t in after if t.task_id == task_id and t.success]
    if not b or not a:
        return None
    pick_a = min(a, key=lambda t: t.turns)
    pick_b = b[0]
    return {"task_id": task_id,
            "before": {"reward": pick_b.reward, "termination": pick_b.termination, "commands": pick_b.commands[:25]},
            "after": {"reward": pick_a.reward, "termination": pick_a.termination, "commands": pick_a.commands[:25]}}


def _program_shift(before: dict[str, Any], after: dict[str, Any]) -> list[tuple[str, float, float]]:
    def shares(summary: dict[str, Any]) -> dict[str, float]:
        pairs = summary.get("top_programs") or []
        total = sum(count for _, count in pairs) or 1
        return {name: count / total for name, count in pairs}
    b, a = shares(before), shares(after)
    rows = [(name, b.get(name, 0.0), a.get(name, 0.0)) for name in set(b) | set(a) if name]
    rows.sort(key=lambda r: abs(r[2] - r[1]), reverse=True)
    return rows[:8]


def _insights(data: dict[str, Any]) -> list[str]:
    out: list[str] = []
    cmp_, base, final = data.get("comparison"), data.get("baseline"), data.get("final")
    if cmp_ and base and final:
        lo, hi = cmp_["delta_ci95"]
        out.append(f"Test pass@1 went from {base['pass@1']:.1%} to {final['pass@1']:.1%} "
                   f"({cmp_['delta_pass@1']:+.1%}, 95% CI {lo:+.1%} to {hi:+.1%}): {cmp_['verdict']}.")
        warm = data.get("warmup_eval")
        if warm:
            out.append(f"Warm-up (SFT) alone took pass@1 from {base['pass@1']:.1%} to {warm['pass@1']:.1%}; "
                       f"RL took it from there to {final['pass@1']:.1%}.")
        if cmp_["newly_solved"]:
            out.append(f"It now solves {len(cmp_['newly_solved'])} held-out task(s) the base model never solved: "
                       + ", ".join(cmp_["newly_solved"][:8]) + ("…" if len(cmp_["newly_solved"]) > 8 else "") + ".")
        if cmp_["no_longer_solved"] or cmp_["regressed"]:
            lost = cmp_["no_longer_solved"] + cmp_["regressed"]
            out.append(f"Watch for regressions: {len(lost)} task(s) got worse ({', '.join(lost[:6])}).")
        bt, ft = base.get("terminations", {}), final.get("terminations", {})
        b_max, f_max = bt.get("max_turns", 0) / max(1, base["episodes"]), ft.get("max_turns", 0) / max(1, final["episodes"])
        if abs(b_max - f_max) >= 0.05:
            out.append(f"Episodes that ran out of turns: {b_max:.0%} before vs {f_max:.0%} after.")
        b_done, f_done = bt.get("done", 0) / max(1, base["episodes"]), ft.get("done", 0) / max(1, final["episodes"])
        if abs(b_done - f_done) >= 0.05:
            out.append(f"Episodes where the agent decided it was finished: {b_done:.0%} before vs {f_done:.0%} after.")
        out.append(f"Average commands per episode: {base['mean_turns']:.1f} before vs {final['mean_turns']:.1f} after.")
        shifts = [r for r in data.get("program_shift", []) if abs(r[2] - r[1]) >= 0.03]
        if shifts:
            desc = ", ".join(f"`{name}` {b:.0%}→{a:.0%}" for name, b, a in shifts[:4])
            out.append(f"Biggest changes in which programs it runs (share of commands): {desc}.")
        unseen = data.get("unseen_categories") or []
        if unseen:
            def unseen_rate(summary: dict[str, Any]) -> float:
                rows = [r for r in summary["per_task"].values() if r["category"] in unseen]
                return mean(r["pass_rate"] for r in rows) if rows else 0.0
            out.append(f"Generalisation: on test categories never seen in training ({', '.join(unseen)}) pass@1 went "
                       f"from {unseen_rate(base):.1%} to {unseen_rate(final):.1%}.")
        bc, fc = base.get("cost") or {}, final.get("cost") or {}
        if bc.get("completion_tokens_per_success") and fc.get("completion_tokens_per_success"):
            out.append(f"Cost per solved attempt: {bc['completion_tokens_per_success']:.0f} → "
                       f"{fc['completion_tokens_per_success']:.0f} generated tokens.")
        gpu_hours = (data.get("training_cost") or {}).get("gpu_hours")
        if gpu_hours:
            out.append(f"Training used {gpu_hours:.2f} GPU-hours ({cmp_['delta_pass@1'] / gpu_hours:+.1%} pass@1 per GPU-hour).")
        if final.get("penalized_episodes"):
            out.append(f"{final['penalized_episodes']} evaluation episode(s) were zeroed by the security penalty.")
        if final.get("episodes_with_severe_flags"):
            out.append(f"Reward hacking: {final['episodes_with_severe_flags']} final-model episode(s) touched the "
                       "grader or the reference solution. Inspect them before trusting the score.")
    elif base:
        out.append(f"Base model pass@1 on the held-out tasks: {base['pass@1']:.1%}. Train to see a before/after comparison.")
    training = data.get("training", {})
    reward = training.get("reward") or []
    if len(reward) >= 10:
        n = max(1, len(reward) // 10)
        first, last = mean(v for _, v in reward[:n]), mean(v for _, v in reward[-n:])
        out.append(f"Training reward moved from {first:.2f} (first 10% of steps) to {last:.2f} (last 10%). "
                   "Rising training reward alone is not proof of learning; the held-out numbers above are.")
    zero = training.get("frac_reward_zero_std") or []
    if zero and mean(v for _, v in zero) > 0.7:
        out.append(f"{mean(v for _, v in zero):.0%} of GRPO groups gave every rollout the same reward (all solved or "
                   "all failed), so they taught nothing. Add tasks of the right difficulty, partial credit, "
                   "or warm-up (warmup.teacher).")
    calib = data.get("calibration") or {}
    if calib.get("enabled") and calib.get("mean_pass_rate", 1) < 0.05:
        out.append("The base model almost never solved a training task during calibration.")
    val = data.get("validation") or {}
    invalid = [t for t in val.get("tasks", []) if t["status"] == "invalid"]
    if invalid:
        out.append(f"{len(invalid)} task(s) were excluded by validation (broken oracle, tests that pass on their own, "
                   "leaks or contamination). See the data-quality section.")
    return out


def collect(run_dir: Path) -> dict[str, Any]:
    state = _read_json(run_dir / "state.json") or {}
    evals = _evals(run_dir)
    baseline = next((e for e in evals if e.get("label") == "baseline"), None)
    trained = [e for e in evals if e.get("label") not in ("baseline", "warmup")]
    warm_eval = next((e for e in evals if e.get("label") == "warmup"), None)
    final = next((e for e in trained if e.get("label") == "final"), trained[-1] if trained else None)
    history = _log_history(run_dir)
    training = {key: _series(history, key) for key, _, _ in TRAIN_KEYS}
    diagnostics = read_jsonl_dicts(run_dir / "grpo" / "diagnostics.jsonl")
    training.update({key: _series(diagnostics, key) for key, _, _ in DIAG_KEYS})
    rollouts = read_jsonl_dicts(run_dir / "grpo" / "rollouts.jsonl")
    runtime = next((e.get("train_runtime") for e in reversed(history) if "train_runtime" in e), None)
    gpus = max(1, len(state.get("gpus") or []))
    train_categories = set(state.get("train_categories") or [])
    data: dict[str, Any] = {
        "run": {**{k: state.get(k) for k in ("name", "model", "policy_base", "created_at", "gpus", "adapter",
                                             "start_adapter")},
                "display_model": _display_model(state)},
        "stages": state.get("stages", {}),
        "validation": _read_json(run_dir / "validation.json"),
        "calibration": state.get("calibration"),
        "warmup": state.get("warmup"),
        "evals": [{k: e.get(k) for k in ("label", "step", "pass@1", "pass_at", "mean_reward", "mean_turns",
                                         "tasks", "episodes", "policy")} for e in evals],
        "baseline": baseline, "final": final,
        "warmup_eval": {k: warm_eval.get(k) for k in ("pass@1", "mean_turns")} if warm_eval else None,
        "comparison": compare(baseline, final) if baseline and final else None,
        "training": training,
        "rollouts": {
            "episodes": len(rollouts),
            "mean_reward": mean(r.get("reward", 0.0) for r in rollouts) if rollouts else None,
            "penalized": sum(1 for r in rollouts if r.get("penalized")),
            "flags": dict(Counter(f["rule"] for r in rollouts for f in r.get("flags", []))),
            "errors": sum(1 for r in rollouts if r.get("error")),
            "latency": _latency(rollouts),
            "reward_mix": _reward_mix(rollouts),
            "flagged": sum(1 for r in rollouts if r.get("flags")),
            "hacking_by_task": hacking_by_task(rollouts),
            "hacking_over_training": hacking_over_time(rollouts),
        },
        "training_cost": {"train_runtime_sec": runtime, "gpus": gpus,
                          "gpu_hours": round(runtime * gpus / 3600, 2) if runtime else None},
        "train_categories": sorted(train_categories),
        "unseen_categories": sorted(c for c in ((baseline or {}).get("by_category") or {})
                                    if train_categories and c not in train_categories),
    }
    data["structure"] = _structure(baseline, final)
    data["trajectory_store"] = _store_summary(run_dir, state.get("name") or run_dir.name)
    data["program_shift"] = _program_shift(baseline, final) if baseline and final else []
    data["failures"] = _failures(run_dir)
    if data["comparison"] and data["comparison"]["newly_solved"]:
        data["example"] = _example(run_dir, data["comparison"]["newly_solved"][0])
    data["insights"] = _insights(data)
    return data


def _structure(baseline: dict[str, Any] | None, final: dict[str, Any] | None) -> dict[str, Any] | None:
    """Base vs trained by tier, by domain combination (seen in training or not) and by milestone, for
    benchmarks that declare them (CrossStack-style metadata)."""
    evals = {label: e for label, e in (("base", baseline), ("trained", final)) if e}
    if not any(e.get("by_tier") or e.get("by_combination") or e.get("milestone_progress") is not None
               for e in evals.values()):
        return None

    def rows(key: str) -> list[dict[str, Any]]:
        names = sorted({n for e in evals.values() for n in (e.get(key) or {})})
        out = []
        for name in names:
            row: dict[str, Any] = {"name": name}
            for label, e in evals.items():
                entry = (e.get(key) or {}).get(name)
                row[label] = entry["pass@1"] if entry else None
                row["tasks"] = (entry or {}).get("tasks", row.get("tasks"))
                if entry and "seen_in_train" in entry:
                    row["seen_in_train"] = entry["seen_in_train"]
            out.append(row)
        return out

    milestones = []
    task_ids = sorted({t for e in evals.values() for t, r in (e.get("per_task") or {}).items() if r.get("milestones")})
    for task_id in task_ids:
        names = next(list(e["per_task"][task_id]["milestones"]) for e in evals.values()
                     if task_id in (e.get("per_task") or {}) and e["per_task"][task_id].get("milestones"))
        for name in names:
            row = {"task": task_id, "milestone": name}
            for label, e in evals.items():
                row[label] = ((e.get("per_task") or {}).get(task_id, {}).get("milestones") or {}).get(name)
            milestones.append(row)
    return {"by_tier": rows("by_tier"), "by_combination": rows("by_combination"),
            "composition": rows("composition"), "milestones": milestones,
            "progress": {label: e.get("milestone_progress") for label, e in evals.items()}}


def _latency(rollouts: list[dict[str, Any]]) -> dict[str, float] | None:
    """Mean seconds per training episode: container start, tool execution, grading, and the rest
    (mostly generation and waiting for the other rollouts of the batch)."""
    timed = [r for r in rollouts if r.get("timing")]
    if not timed:
        return None
    parts = {key: mean(r["timing"].get(key, 0.0) for r in timed) for key in ("start_sec", "tools_sec", "verify_sec")}
    wall = mean(r.get("duration_sec", 0.0) for r in timed)
    parts["other_sec"] = max(0.0, wall - sum(parts.values()))
    parts["episode_sec"] = wall
    return {k: round(v, 2) for k, v in parts.items()}


def _reward_mix(rollouts: list[dict[str, Any]], buckets: int = 4) -> list[dict[str, Any]]:
    """Share of failed / partial / solved rollouts in each quarter of training."""
    if not rollouts:
        return []
    size = max(1, -(-len(rollouts) // buckets))
    mix = []
    for i in range(0, len(rollouts), size):
        chunk = rollouts[i:i + size]
        rewards = [float(r.get("reward", 0.0)) for r in chunk]
        mix.append({"episodes": f"{i + 1}-{i + len(chunk)}",
                    "failed": sum(r <= 0 for r in rewards) / len(rewards),
                    "partial": sum(0 < r < 1 for r in rewards) / len(rewards),
                    "solved": sum(r >= 1 for r in rewards) / len(rewards)})
    return mix


def _store_summary(run_dir: Path, run_name: str) -> dict[str, Any] | None:
    """What this run added to the project's trajectory store, by source."""
    try:
        import yaml

        from ..replay.store import TrajectoryStore
        config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
        if not (config.get("replay") or {}).get("enabled", True):
            return None
        root = Path((config.get("paths") or {}).get("trajectory_store", ""))
        if not (root / "index.sqlite").is_file():
            return None
        store = TrajectoryStore(root)
        try:
            rows = store.query(run=run_name, include_severe=True, dedupe=False)
            total = store.count()
        finally:
            store.close()
    except Exception:
        return None
    by_source: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = by_source.setdefault(row["source"], {"trajectories": 0, "solved": 0, "with_tokens": 0,
                                                    "with_logprobs": 0, "tampered": 0})
        item["trajectories"] += 1
        item["solved"] += row["success"]
        item["with_tokens"] += row["has_tokens"]
        item["with_logprobs"] += row["has_logprobs"]
        item["tampered"] += row["severe"]
    return {"store": str(root), "store_total": total, "by_source": by_source}


def read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows
