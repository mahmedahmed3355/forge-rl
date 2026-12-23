"""Render the collected report data as Markdown."""
from __future__ import annotations

from typing import Any

from ..eval.failures import ORDER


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
    lines += _structure_md(data.get("structure"))
    if data["evals"]:
        lines += ["## Checkpoints", "", "| checkpoint | step | pass@1 |", "|---|---|---|"]
        lines += [f"| {e['label']} | {e['step'] if e['step'] is not None else ''} | {e['pass@1']:.1%} |"
                  for e in data["evals"]]
    return "\n".join(lines) + "\n"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _structure_md(structure: dict[str, Any] | None) -> list[str]:
    """Tiers, domain combinations (seen in training or not) and milestones, base vs trained."""
    if not structure:
        return []
    labels = [k for k in ("base", "trained") if k in structure["progress"]]
    head = " | ".join(labels)
    lines: list[str] = []
    if structure["by_tier"]:
        lines += ["## By tier", "", f"| tier | tasks | {head} |", "|---|---|" + "---|" * len(labels)]
        lines += [f"| {r['name']} | {r['tasks']} | " + " | ".join(_pct(r.get(k)) for k in labels) + " |"
                  for r in structure["by_tier"]] + [""]
    if structure["by_combination"]:
        lines += ["## By domain combination", "", "A combination never seen in training measures whether the agent "
                  "combines skills it learned separately.", "",
                  f"| domains | in training | tasks | {head} |", "|---|---|---|" + "---|" * len(labels)]
        lines += [f"| {r['name']} | {'yes' if r.get('seen_in_train') else 'no'} | {r['tasks']} | "
                  + " | ".join(_pct(r.get(k)) for k in labels) + " |" for r in structure["by_combination"]]
        unseen = next((r for r in structure["composition"] if r["name"] == "unseen"), None)
        if unseen:
            lines += ["", "Multi-domain tasks with an unseen combination: "
                      + ", ".join(f"{k} {_pct(unseen.get(k))}" for k in labels)]
        lines.append("")
    if structure["milestones"]:
        progress = ", ".join(f"{k} {_pct(structure['progress'].get(k))}" for k in labels)
        lines += ["## Milestones", "", f"Share of the open milestones passed per episode: {progress}.", "",
                  f"| task | milestone | {head} |", "|---|---|" + "---|" * len(labels)]
        lines += [f"| {r['task']} | {r['milestone']} | " + " | ".join(_pct(r.get(k)) for k in labels) + " |"
                  for r in structure["milestones"]] + [""]
    return lines
