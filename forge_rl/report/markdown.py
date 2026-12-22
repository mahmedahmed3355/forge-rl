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
    if data["evals"]:
        lines += ["## Checkpoints", "", "| checkpoint | step | pass@1 |", "|---|---|---|"]
        lines += [f"| {e['label']} | {e['step'] if e['step'] is not None else ''} | {e['pass@1']:.1%} |"
                  for e in data["evals"]]
    return "\n".join(lines) + "\n"
