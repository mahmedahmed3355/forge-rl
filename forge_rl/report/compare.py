"""Compare several runs: seed studies and ablations.

`forge compare runA runB runC` lines up base / warm-up / final held-out pass@1 of
each run, reports mean and spread for runs that share a configuration (seeds),
and lists which config keys differ between runs (the ablation axis).

Typical studies (see docs/experiments.md):
* seeds:        the same config with `-s train.seed=1`, `2`, `3`
* GRPO vs SFT:  the warm-up model is measured on its own inside every run (label `warmup`)
* no warm-up:   `-s warmup.enabled=false`
* more attempts instead of training: compare base pass@k with trained pass@1
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import yaml

from ..eval.evaluate import load_summary

IGNORED_KEYS = {"paths.runs_dir", "paths.cache_dir", "paths.train_tasks", "paths.test_tasks", "paths.trajectory_store"}


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_flatten(value, name + "."))
        else:
            out[name] = value
    return out


def _run_row(run_dir: Path) -> dict[str, Any]:
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    evals = {label: load_summary(run_dir / "eval" / f"{label}.json") for label in ("baseline", "warmup", "final")}
    row: dict[str, Any] = {"run": run_dir.name, "model": state.get("base_model") or state.get("model"),
                           "start_adapter": state.get("start_adapter"),
                           "config": {k: v for k, v in _flatten(config).items() if k not in IGNORED_KEYS}}
    for label, summary in evals.items():
        row[label] = summary.get("pass@1") if summary else None
        ks = [k for k in (summary or {}).get("pass_at", {}) if k != "pass@1"]
        if summary and ks:
            row[f"{label}_{ks[-1]}"] = summary["pass_at"][ks[-1]]["value"]
    row["gain"] = (row["final"] - row["baseline"]) if row["final"] is not None and row["baseline"] is not None else None
    return row


def compare_runs(run_dirs: list[Path]) -> dict[str, Any]:
    rows = [_run_row(d) for d in run_dirs]
    keys = set().union(*(r["config"] for r in rows)) if rows else set()
    differing = sorted(k for k in keys if len({json.dumps(r["config"].get(k), sort_keys=True) for r in rows}) > 1)
    seed_only = differing in ([], ["train.seed"])
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        signature = json.dumps({k: row["config"].get(k) for k in differing if k != "train.seed"}, sort_keys=True)
        groups.setdefault(signature, []).append(row)
    aggregates = []
    for signature, members in groups.items():
        entry: dict[str, Any] = {"setting": json.loads(signature), "runs": [m["run"] for m in members]}
        for metric in ("baseline", "warmup", "final", "gain"):
            values = [m[metric] for m in members if m[metric] is not None]
            if values:
                entry[metric] = {"mean": mean(values), "std": pstdev(values) if len(values) > 1 else 0.0,
                                 "min": min(values), "max": max(values), "n": len(values)}
        aggregates.append(entry)
    for row in rows:
        row.pop("config")
    return {"runs": rows, "differing_config": differing, "seed_study": seed_only and len(rows) > 1,
            "groups": aggregates}


def render_markdown(result: dict[str, Any]) -> str:
    def pct(value: float | None) -> str:
        return "–" if value is None else f"{value:.1%}"
    lines = ["| run | base | warm-up | final | gain |", "|---|---|---|---|---|"]
    for r in result["runs"]:
        gain = "–" if r["gain"] is None else f"{r['gain']:+.1%}"
        lines.append(f"| {r['run']} | {pct(r['baseline'])} | {pct(r['warmup'])} | {pct(r['final'])} | {gain} |")
    lines.append("")
    lines.append("Config keys that differ: " + (", ".join(result["differing_config"]) or "none"))
    for group in result["groups"]:
        if "final" in group:
            f = group["final"]
            lines.append(f"- {json.dumps(group['setting']) if group['setting'] else 'all runs'}: final pass@1 "
                         f"{f['mean']:.1%} ± {f['std']:.1%} over {f['n']} run(s) (range {f['min']:.1%}–{f['max']:.1%})")
    return "\n".join(lines) + "\n"
