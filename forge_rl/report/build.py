"""Build the run report: what the agent learned, how good it is now, and how much it improved.

Writes `report/report.html` (self-contained, opens offline), `report/report.md`
and `report/report.json` inside the run directory.
"""
from __future__ import annotations

import html
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from ..agent.loop import read_jsonl
from ..eval.failures import ADVICE, ORDER, failure_summary
from ..eval.metrics import compare
from .charts import grouped_bars, line_chart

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
        },
        "training_cost": {"train_runtime_sec": runtime, "gpus": gpus,
                          "gpu_hours": round(runtime * gpus / 3600, 2) if runtime else None},
        "train_categories": sorted(train_categories),
        "unseen_categories": sorted(c for c in ((baseline or {}).get("by_category") or {})
                                    if train_categories and c not in train_categories),
    }
    data["trajectory_store"] = _store_summary(run_dir, state.get("name") or run_dir.name)
    data["program_shift"] = _program_shift(baseline, final) if baseline and final else []
    data["failures"] = _failures(run_dir)
    if data["comparison"] and data["comparison"]["newly_solved"]:
        data["example"] = _example(run_dir, data["comparison"]["newly_solved"][0])
    data["insights"] = _insights(data)
    return data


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


# ------------------------------------------------------------------ rendering
def _e(value: Any) -> str:
    return html.escape(str(value))


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.1%}"


def _md_inline(text: str) -> str:
    """Render the tiny subset of markdown used in insights (`code`)."""
    parts = text.split("`")
    return "".join(_e(p) if i % 2 == 0 else f"<code>{_e(p)}</code>" for i, p in enumerate(parts))


def render_html(data: dict[str, Any]) -> str:
    run, base, final, cmp_ = data["run"], data.get("baseline"), data.get("final"), data.get("comparison")
    tiles = []
    if base:
        tiles.append(("Base model pass@1", _pct(base["pass@1"]), f"{base['tasks']} held-out tasks"))
    if final:
        tiles.append(("Trained pass@1", _pct(final["pass@1"]), final.get("label", "")))
    if cmp_:
        lo, hi = cmp_["delta_ci95"]
        tiles.append(("Change", f"{cmp_['delta_pass@1']:+.1%}", f"95% CI {lo:+.1%} … {hi:+.1%}"))
        tiles.append(("Newly solved tasks", str(len(cmp_["newly_solved"])),
                      f"{len(cmp_['no_longer_solved']) + len(cmp_['regressed'])} got worse"))
    if final:
        ks = [k for k in final.get("pass_at", {}) if k != "pass@1"]
        if ks:
            tiles.append((f"Trained {ks[-1]}", _pct(final["pass_at"][ks[-1]]["value"]), "any of k attempts"))

    sections: list[str] = []
    sections.append("<section><h2>What the agent learned</h2><ul class='insights'>"
                    + "".join(f"<li>{_md_inline(i)}</li>" for i in data["insights"]) + "</ul></section>")

    curve = [(float(e["step"] or 0), e["pass@1"]) for e in data["evals"] if e["label"] not in ("baseline", "warmup")]
    if curve:
        start = next((e for e in data["evals"] if e["label"] == "warmup"), None) or (
            next((e for e in data["evals"] if e["label"] == "baseline"), None))
        if start and all(x > 0 for x, _ in curve):
            curve.insert(0, (0.0, start["pass@1"]))
        chart = line_chart([("Trained", "--series-1", curve)], title="Held-out pass@1 by training step",
                           x_label="training step", percent=True, y_min=0,
                           reference=("base model", base["pass@1"]) if base else None)
        table = "".join(f"<tr><td>{_e(e['label'])}</td><td>{_e(e['step'] if e['step'] is not None else '')}</td>"
                        f"<td>{_pct(e['pass@1'])}</td><td>{e['mean_reward']:.3f}</td><td>{e['mean_turns']:.1f}</td></tr>"
                        for e in data["evals"])
        sections.append("<section><h2>Learning curve (held-out test tasks)</h2>" + chart +
                        "<details><summary>Table view</summary><table><tr><th>checkpoint</th><th>step</th>"
                        "<th>pass@1</th><th>mean reward</th><th>commands / episode</th></tr>"
                        + table + "</table></details></section>")

    if base and final:
        cats = sorted(set(base.get("by_category", {})) | set(final.get("by_category", {})))
        if cats:
            before = [base["by_category"].get(c, {}).get("pass@1", 0.0) for c in cats]
            after = [final["by_category"].get(c, {}).get("pass@1", 0.0) for c in cats]
            unseen = set(data.get("unseen_categories") or [])
            labels = [f"{c} (unseen)" if c in unseen else c for c in cats]
            chart = grouped_bars(labels, [("Base model", "--series-1", before), ("Trained", "--series-2", after)],
                                 title="pass@1 by category")
            legend = ("<div class='legend'><span><i style='background:var(--series-1)'></i>Base model</span>"
                      "<span><i style='background:var(--series-2)'></i>Trained</span></div>")
            sections.append("<section><h2>Level by category</h2>" + legend + chart + "</section>")

        rows = []
        bt, ft = base["per_task"], final["per_task"]
        for task_id in sorted(set(bt) | set(ft)):
            b, f = bt.get(task_id), ft.get(task_id)
            bv, fv = (b or {}).get("pass_rate"), (f or {}).get("pass_rate")
            delta = (fv - bv) if bv is not None and fv is not None else None
            status = ""
            if delta is not None:
                status = ("<span class='good'>▲ better</span>" if delta > 0 else
                          "<span class='bad'>▼ worse</span>" if delta < 0 else "<span class='muted'>= same</span>")
            rows.append(f"<tr><td>{_e(task_id)}</td><td>{_e((b or f)['category'])}</td><td>{_pct(bv)}</td>"
                        f"<td>{_pct(fv)}</td><td>{status}</td></tr>")
        sections.append("<section><h2>Every held-out task</h2><table><tr><th>task</th><th>category</th>"
                        "<th>base pass rate</th><th>trained pass rate</th><th>change</th></tr>"
                        + "".join(rows) + "</table></section>")

        term_keys = sorted(set(base["terminations"]) | set(final["terminations"]))
        term_rows = "".join(f"<tr><td>{_e(k)}</td><td>{base['terminations'].get(k, 0) / base['episodes']:.0%}</td>"
                            f"<td>{final['terminations'].get(k, 0) / final['episodes']:.0%}</td></tr>" for k in term_keys)
        shift_rows = "".join(f"<tr><td><code>{_e(n)}</code></td><td>{b:.0%}</td><td>{a:.0%}</td></tr>"
                             for n, b, a in data["program_shift"])
        sections.append(
            "<section><h2>Behaviour</h2><div class='two'><div><h3>How episodes ended</h3><table><tr><th>reason</th>"
            f"<th>base</th><th>trained</th></tr>{term_rows}</table></div><div><h3>Programs it runs (share)</h3>"
            f"<table><tr><th>program</th><th>base</th><th>trained</th></tr>{shift_rows}</table></div></div>"
            f"<p class='muted'>Commands per episode: {base['mean_turns']:.1f} → {final['mean_turns']:.1f}. "
            f"Tokens per episode: {base['mean_completion_tokens']:.0f} → {final['mean_completion_tokens']:.0f}. "
            + (f"Generated tokens per solved attempt: {base['cost']['completion_tokens_per_success']:.0f} → "
               f"{final['cost']['completion_tokens_per_success']:.0f}." if (base.get('cost') or {}).get(
                   'completion_tokens_per_success') and (final.get('cost') or {}).get('completion_tokens_per_success')
               else "") + "</p>"
            "</section>")

    failures = data.get("failures") or {}
    if failures:
        labels = [k for k in ("baseline", "final") if k in failures]
        kinds = [k for k in ORDER if any(failures[label]["categories"].get(k) for label in labels)]
        if kinds:
            head = "".join(f"<th>{'base' if label == 'baseline' else 'trained'}</th>" for label in labels)
            fail_rows = "".join(
                f"<tr><td>{_e(kind.replace('_', ' '))}</td>"
                + "".join(f"<td>{failures[label]['categories'].get(kind, 0)}</td>" for label in labels)
                + f"<td class='muted'>{_e(ADVICE[kind])}</td></tr>" for kind in kinds)
            sections.append("<section><h2>Why attempts failed</h2><table><tr><th>reason</th>" + head
                            + "<th>what it points at</th></tr>" + fail_rows + "</table><p class='muted'>Failed attempts "
                            "on held-out tasks, classified by rules (forge_rl/eval/failures.py). Also: "
                            "<code>forge failures</code>.</p></section>")

    example = data.get("example")
    if example:
        def cmds(items: list[str]) -> str:
            return "".join(f"<li><code>{_e(c[:200])}</code></li>" for c in items) or "<li class='muted'>no commands</li>"
        sections.append(
            f"<section><h2>Example: {_e(example['task_id'])}</h2><div class='two'>"
            f"<div><h3>Base model (reward {example['before']['reward']:.2f}, {_e(example['before']['termination'])})</h3>"
            f"<ol class='cmds'>{cmds(example['before']['commands'])}</ol></div>"
            f"<div><h3>Trained (reward {example['after']['reward']:.2f})</h3>"
            f"<ol class='cmds'>{cmds(example['after']['commands'])}</ol></div></div></section>")

    training = data.get("training", {})
    charts = []
    for key, title, percent in TRAIN_KEYS + DIAG_KEYS:
        points = training.get(key) or []
        if len(points) >= 2:
            charts.append(f"<h3>{_e(title)}</h3>" + line_chart([(key.split("/")[-1], "--series-1", points)],
                                                               title=title, x_label="training step", percent=percent,
                                                               label_ends=False))
    roll = data.get("rollouts", {})
    if charts or roll.get("episodes"):
        roll_line = ""
        if roll.get("episodes"):
            roll_line = (f"<p class='muted'>{roll['episodes']} training episodes; mean reward "
                         f"{roll['mean_reward']:.3f}; {roll['penalized']} zeroed for tampering with the grader; "
                         f"{roll['errors']} with sandbox or verifier errors.</p>")
        extra = ""
        latency = roll.get("latency")
        if latency:
            extra += ("<h3>Where an episode's time goes (seconds, mean)</h3><table><tr><th>container start</th>"
                      "<th>tool execution</th><th>grading</th><th>generation &amp; waiting</th><th>total</th></tr>"
                      f"<tr><td>{latency['start_sec']}</td><td>{latency['tools_sec']}</td><td>{latency['verify_sec']}</td>"
                      f"<td>{latency['other_sec']}</td><td>{latency['episode_sec']}</td></tr></table>")
        mix = roll.get("reward_mix") or []
        if mix:
            extra += ("<h3>Rollout outcomes over training</h3><table><tr><th>episodes</th><th>failed (0)</th>"
                      "<th>partial</th><th>solved (1)</th></tr>" + "".join(
                          f"<tr><td>{m['episodes']}</td><td>{m['failed']:.0%}</td><td>{m['partial']:.0%}</td>"
                          f"<td>{m['solved']:.0%}</td></tr>" for m in mix) + "</table>")
        cost = data.get("training_cost") or {}
        if cost.get("gpu_hours"):
            extra += f"<p class='muted'>Training time: {cost['gpu_hours']} GPU-hours on {cost['gpus']} GPU(s).</p>"
        sections.append("<section><h2>Training health</h2>" + roll_line + extra + "".join(charts) + "</section>")

    flags: Counter[str] = Counter()
    for summary in (base, final):
        if summary:
            flags.update(summary.get("hacking_flags", {}))
    flags.update(roll.get("flags", {}))
    if flags:
        sections.append("<section><h2>Reward-hacking checks</h2><table><tr><th>flag</th><th>episodes</th></tr>"
                        + "".join(f"<tr><td>{_e(k)}</td><td>{v}</td></tr>" for k, v in flags.most_common())
                        + "</table></section>")

    store = data.get("trajectory_store")
    if store and store["by_source"]:
        store_rows = "".join(f"<tr><td>{_e(src)}</td><td>{v['trajectories']}</td><td>{v['solved']}</td>"
                       f"<td>{v['with_tokens']}</td><td>{v['with_logprobs']}</td><td>{v['tampered']}</td></tr>"
                       for src, v in sorted(store["by_source"].items()))
        sections.append("<section><h2>Trajectory store</h2><p class='muted'>Every attempt of this run is kept for "
                        f"later learning ({store['store_total']} trajectories in the project store). Inspect them with "
                        "<code>forge traj stats</code> and <code>forge traj show</code>.</p><table><tr><th>source</th>"
                        "<th>trajectories</th><th>solved</th><th>with token ids</th><th>with log-probs</th>"
                        f"<th>tampered</th></tr>{store_rows}</table></section>")

    val = data.get("validation") or {}
    if val:
        bad = [t for t in val.get("tasks", []) if t["status"] != "valid"]
        counts = val.get("counts", {})
        count_txt = "; ".join(f"{split}: {c.get('valid', 0)} valid, {c.get('invalid', 0)} invalid, "
                              f"{c.get('unverified', 0)} unverified" for split, c in counts.items())
        bad_rows = "".join(f"<tr><td>{_e(t['task_id'])}</td><td>{_e(t['split'])}</td><td>{_e(t['status'])}</td>"
                           f"<td>{_e('; '.join(t.get('reasons') or t.get('warnings') or []))[:400]}</td></tr>"
                           for t in bad)
        calib = data.get("calibration") or {}
        calib_txt = ""
        if calib.get("enabled"):
            calib_txt = (f"<p>Calibration: base model solved {calib['mean_pass_rate']:.0%} of training attempts; "
                         f"{len(calib['selected'])} training tasks kept, {len(calib.get('dropped', {}))} dropped.</p>")
        warm = data.get("warmup") or {}
        warm_txt = ""
        if warm:
            warm_txt = (f"<p>Warm-up: {'ran' if warm.get('ran') else 'did not run'} — {_e(warm.get('reason', ''))}"
                        + (f" ({warm.get('examples')} trajectories from {_e(warm.get('source'))})" if warm.get('ran') else "")
                        + "</p>")
        sections.append(f"<section><h2>Data quality</h2><p>{_e(count_txt)}</p>{calib_txt}{warm_txt}"
                        + ("<table><tr><th>task</th><th>split</th><th>status</th><th>why</th></tr>" + bad_rows + "</table>"
                           if bad_rows else "<p>All tasks passed validation.</p>") + "</section>")

    created = datetime.fromtimestamp(run.get("created_at") or 0).strftime("%Y-%m-%d %H:%M") if run.get("created_at") else ""
    tiles_html = "".join(f"<div class='tile'><div class='k'>{_e(k)}</div><div class='v'>{_e(v)}</div>"
                         f"<div class='s'>{_e(s)}</div></div>" for k, v, s in tiles)
    return (_TEMPLATE
            .replace("{{title}}", _e(f"forge-rl report · {run.get('name') or ''}"))
            .replace("{{name}}", _e(run.get("name") or ""))
            .replace("{{meta}}", _e(f"model {run.get('display_model') or run.get('model')} · created {created}"))
            .replace("{{tiles}}", tiles_html)
            .replace("{{sections}}", "".join(sections)))


def render_md(data: dict[str, Any]) -> str:
    run, base, final, cmp_ = data["run"], data.get("baseline"), data.get("final"), data.get("comparison")
    lines = [f"# forge-rl report: {run.get('name')}", "", f"Model: `{run.get('display_model') or run.get('model')}`", ""]
    if base and final and cmp_:
        lo, hi = cmp_["delta_ci95"]
        lines += ["| | base | trained |", "|---|---|---|",
                  f"| pass@1 | {base['pass@1']:.1%} | {final['pass@1']:.1%} |",
                  f"| commands / episode | {base['mean_turns']:.1f} | {final['mean_turns']:.1f} |", "",
                  f"Change: {cmp_['delta_pass@1']:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}) — {cmp_['verdict']}", ""]
    lines += ["## What the agent learned", ""] + [f"- {i}" for i in data["insights"]] + [""]
    failures = data.get("failures") or {}
    if failures:
        labels = [k for k in ("baseline", "final") if k in failures]
        kinds = [k for k in ORDER if any(failures[label]["categories"].get(k) for label in labels)]
        if kinds:
            lines += ["## Why attempts failed", "", "| reason | " + " | ".join(labels) + " |",
                      "|---|" + "---|" * len(labels)]
            lines += [f"| {k.replace('_', ' ')} | " + " | ".join(str(failures[label]["categories"].get(k, 0))
                                                             for label in labels) + " |" for k in kinds]
            lines.append("")
    if data["evals"]:
        lines += ["## Checkpoints", "", "| checkpoint | step | pass@1 |", "|---|---|---|"]
        lines += [f"| {e['label']} | {e['step'] if e['step'] is not None else ''} | {e['pass@1']:.1%} |"
                  for e in data["evals"]]
    return "\n".join(lines) + "\n"


def build_report(run_dir: Path) -> dict[str, Path]:
    data = collect(run_dir)
    out = run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in data.items() if k not in ("baseline", "final")}
    for key in ("baseline", "final"):
        if data.get(key):
            slim[key] = {k: v for k, v in data[key].items()}
    paths = {"html": out / "report.html", "md": out / "report.md", "json": out / "report.json"}
    paths["html"].write_text(render_html(data), encoding="utf-8")
    paths["md"].write_text(render_md(data), encoding="utf-8")
    paths["json"].write_text(json.dumps(slim, indent=2, default=str), encoding="utf-8")
    return paths


_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{title}}</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--border:#e4e4e0;--text-primary:#191919;
--text-secondary:#666666;--grid:#ececec;--series-1:#257de0;--series-2:#f47230;--good:#0a7a1f;--bad:#c62f30}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222221;--border:#333;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2c2c2c;
--series-1:#338ced;--series-2:#e76624;--good:#0aac23;--bad:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;--border:#333;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2c2c2c;--series-1:#338ced;--series-2:#e76624;--good:#0aac23;--bad:#eb6263}
*{box-sizing:border-box}body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:32px 20px}
main{max-width:980px;margin:0 auto}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:0 0 12px}
h3{font-size:14px;margin:14px 0 6px;color:var(--text-secondary);font-weight:600}
.meta,.muted{color:var(--text-secondary)}section{background:var(--surface-2);border:1px solid var(--border);
border-radius:12px;padding:20px;margin:16px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:20px 0}
.tile{background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.tile .k{font-size:13px;color:var(--text-secondary)}.tile .v{font-size:28px;font-weight:650;margin:2px 0}
.tile .s{font-size:12px;color:var(--text-secondary)}
.insights li{margin:6px 0}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace}
.two{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media(max-width:720px){.two{grid-template-columns:1fr}}
.cmds{padding-left:22px;margin:0}.cmds li{margin:3px 0;word-break:break-all}
.good{color:var(--good)}.bad{color:var(--bad)}details{margin-top:10px}summary{cursor:pointer;color:var(--text-secondary)}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text-secondary);margin-bottom:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
svg.chart{width:100%;height:auto;display:block}svg .grid{stroke:var(--grid);stroke-width:1}
svg .tick,svg .axis-label,svg .ref-label{fill:var(--text-secondary);font-size:11px}
svg .end-label{fill:var(--text-primary);font-size:12px}svg .line{fill:none;stroke-width:2;stroke-linejoin:round}
svg .dot{stroke:var(--surface-2);stroke-width:2}svg .ref{stroke:var(--text-secondary);stroke-dasharray:4 4;stroke-width:1.5}
svg .hit{fill:transparent;cursor:default}svg .hit:hover{fill:var(--text-primary);fill-opacity:.06}
#tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);font-size:12px;
padding:4px 8px;border-radius:6px;opacity:0;transition:opacity .1s;white-space:nowrap;z-index:9}
</style></head>
<body><div class="viz-root"><main>
<h1>{{name}}</h1><div class="meta">{{meta}}</div>
<div class="tiles">{{tiles}}</div>
{{sections}}
<p class="muted">Generated by forge-rl. Scores are measured only on held-out test tasks that passed validation.</p>
</main><div id="tip"></div></div>
<script>
(function(){var tip=document.getElementById('tip');
document.addEventListener('mousemove',function(e){var t=e.target.closest&&e.target.closest('[data-tip]');
if(!t){tip.style.opacity=0;return}tip.textContent=t.getAttribute('data-tip');tip.style.opacity=1;
tip.style.left=Math.min(e.clientX+12,window.innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY+14)+'px';});})();
</script></body></html>
"""
