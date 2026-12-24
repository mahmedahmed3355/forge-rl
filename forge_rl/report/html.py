"""Render the collected report data as one self-contained HTML page (opens offline)."""
from __future__ import annotations

import html
from collections import Counter
from datetime import datetime
from typing import Any

from ..eval.failures import ADVICE, ORDER
from .charts import grouped_bars, line_chart
from .collect import DIAG_KEYS, TRAIN_KEYS


def _e(value: Any) -> str:
    return html.escape(str(value))


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.1%}"


def _structure_html(structure: dict[str, Any] | None) -> str:
    """Tiers, domain combinations (seen in training or not) and milestones, base vs trained."""
    if not structure:
        return ""
    labels = [k for k in ("base", "trained") if k in structure["progress"]]
    head = "".join(f"<th>{_e(k)} pass@1</th>" for k in labels)
    parts = []
    if structure["by_tier"]:
        rows = "".join(f"<tr><td>{_e(r['name'])}</td><td>{_e(r['tasks'])}</td>"
                       + "".join(f"<td>{_pct(r.get(k))}</td>" for k in labels) + "</tr>"
                       for r in structure["by_tier"])
        parts.append(f"<h3>By tier</h3><table><tr><th>tier</th><th>tasks</th>{head}</tr>{rows}</table>")
    if structure["by_combination"]:
        rows = "".join(f"<tr><td>{_e(r['name'])}</td><td>{'yes' if r.get('seen_in_train') else 'no'}</td>"
                       f"<td>{_e(r['tasks'])}</td>" + "".join(f"<td>{_pct(r.get(k))}</td>" for k in labels)
                       + "</tr>" for r in structure["by_combination"])
        parts.append("<h3>By domain combination</h3><p class='muted'>A combination never seen in training "
                     "measures whether the agent combines skills it learned separately.</p>"
                     f"<table><tr><th>domains</th><th>in training</th><th>tasks</th>{head}</tr>{rows}</table>")
    if structure["milestones"]:
        progress = ", ".join(f"{_e(k)} {_pct(structure['progress'].get(k))}" for k in labels)
        rows = "".join(f"<tr><td>{_e(r['task'])}</td><td>{_e(r['milestone'])}</td>"
                       + "".join(f"<td>{_pct(r.get(k))}</td>" for k in labels) + "</tr>"
                       for r in structure["milestones"])
        parts.append(f"<h3>Milestones</h3><p>Share of the open milestones passed per episode: {progress}.</p>"
                     f"<table><tr><th>task</th><th>milestone</th>{head}</tr>{rows}</table>")
    return "<section><h2>Tiers, combinations and milestones</h2>" + "".join(parts) + "</section>"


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
        sections.append(_structure_html(data.get("structure")))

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
                        + "</table>" + _hacking_html(roll, final or {}) + "</section>")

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


def _hacking_html(roll: dict[str, Any], final: dict[str, Any]) -> str:
    """Flag rate over training and per task (training rollouts, final evaluation)."""
    out = ""
    over = roll.get("hacking_over_training") or []
    if over and roll.get("hacking_by_task"):
        out += ("<h3>During training</h3><p class='muted'>Share of GRPO rollouts with a flag, in the order they "
                "ran.</p><table><tr><th>rollouts</th><th>flagged</th><th>severe</th></tr>"
                + "".join(f"<tr><td>{w['from']}-{w['to']}</td><td>{w['flagged_rate']:.0%}</td>"
                          f"<td>{w['severe_rate']:.0%}</td></tr>" for w in over) + "</table>")
    for title, rows in (("Training rollouts by task", roll.get("hacking_by_task") or []),
                        ("Final evaluation by task", final.get("hacking_by_task") or [])):
        if rows:
            out += (f"<h3>{_e(title)}</h3><table><tr><th>task</th><th>episodes</th><th>flagged</th><th>severe</th>"
                    "<th>rate</th><th>flags</th></tr>"
                    + "".join(f"<tr><td>{_e(r['task_id'])}</td><td>{r['episodes']}</td><td>{r['flagged']}</td>"
                              f"<td>{r['severe']}</td><td>{r['rate']:.0%}</td>"
                              f"<td>{_e(', '.join(f'{k} ({v})' for k, v in list(r['rules'].items())[:4]))}</td></tr>"
                              for r in rows[:15]) + "</table>")
    return out

