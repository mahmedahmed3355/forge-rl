"""Build the run report: what the agent learned, how good it is now, and how much it improved.

Writes `report/report.html` (self-contained, opens offline), `report/report.md`
and `report/report.json` inside the run directory. `collect` gathers the data; `html` and
`markdown` only render it.
"""
from __future__ import annotations

import json
from pathlib import Path

from .collect import collect, read_jsonl_dicts
from .html import render_html
from .markdown import render_md

__all__ = ["build_report", "collect", "read_jsonl_dicts", "render_html", "render_md"]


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
