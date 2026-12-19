"""Tiny dependency-free SVG charts for the self-contained HTML report.

Colors come from CSS custom properties defined in the report page (validated
reference palette, light + dark). Every mark carries a `data-tip` used by the
page's hover tooltip, and the hit target is larger than the mark itself.
"""
from __future__ import annotations

import html
import math
from collections.abc import Sequence

W, H = 640, 260
PAD_L, PAD_R, PAD_T, PAD_B = 52, 96, 16, 42


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _nice_ticks(lo: float, hi: float, count: int = 5, integer: bool = False) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / count
    if integer:
        raw = max(raw, 1.0)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks, value = [], start
    while value <= hi + step * 0.5:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _fmt(value: float, percent: bool) -> str:
    if percent:
        return f"{value * 100:.0f}%"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


def line_chart(series: Sequence[tuple[str, str, list[tuple[float, float]]]], *, title: str, x_label: str,
               percent: bool = False, y_min: float | None = None, y_max: float | None = None,
               reference: tuple[str, float] | None = None, label_ends: bool = True) -> str:
    """series: [(name, css_var, [(x, y), ...])]."""
    points = [p for _, _, pts in series for p in pts]
    if not points:
        return ""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points] + ([reference[1]] if reference else [])
    x_lo, x_hi = min(xs), max(xs)
    if x_hi == x_lo:
        x_lo, x_hi = x_lo - 1, x_hi + 1
    lo = min(ys) if y_min is None else y_min
    hi = max(ys) if y_max is None else y_max
    if hi == lo:
        hi = lo + (1 if not percent else 0.1)
    ticks = _nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    pad_r = PAD_R if (label_ends or reference) else 24
    pw, ph = W - PAD_L - pad_r, H - PAD_T - PAD_B

    def sx(x: float) -> float:
        return PAD_L + (x - x_lo) / (x_hi - x_lo) * pw

    def sy(y: float) -> float:
        return PAD_T + ph - (y - lo) / (hi - lo) * ph

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{_esc(title)}" class="chart">']
    for t in ticks:
        y = sy(t)
        parts.append(f'<line x1="{PAD_L}" x2="{PAD_L + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{PAD_L - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{_fmt(t, percent)}</text>')
    for t in _nice_ticks(x_lo, x_hi, 6, integer=True):
        if x_lo <= t <= x_hi:
            parts.append(f'<text x="{sx(t):.1f}" y="{H - 22}" class="tick" text-anchor="middle">{_fmt(t, False)}</text>')
    parts.append(f'<text x="{PAD_L + pw / 2:.1f}" y="{H - 5}" class="axis-label" text-anchor="middle">{_esc(x_label)}</text>')
    end_ys = [sy(sorted(pts)[-1][1]) for _, _, pts in series if pts] if label_ends else []
    if reference:
        y = sy(reference[1])
        parts.append(f'<line x1="{PAD_L}" x2="{PAD_L + pw}" y1="{y:.1f}" y2="{y:.1f}" class="ref"/>')
        label_y = y + 4
        if any(abs(e - y) < 16 for e in end_ys):   # keep the reference label clear of the series end label
            label_y = y + 18 if y + 18 < PAD_T + ph + 4 else y - 12
        parts.append(f'<text x="{PAD_L + pw + 6}" y="{label_y:.1f}" class="ref-label">{_esc(reference[0])} '
                     f'{_fmt(reference[1], percent)}</text>')
    for name, var, pts in series:
        pts = sorted(pts)
        if len(pts) > 1:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
            parts.append(f'<path d="{d}" class="line" style="stroke:var({var})"/>')
        dense = len(pts) > 40
        for x, y in pts:
            tip = f"{name} · step {_fmt(x, False)}: {_fmt(y, percent)}"
            if not dense:
                parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" class="dot" style="fill:var({var})"/>')
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="10" class="hit" data-tip="{_esc(tip)}"/>')
        if label_ends and pts:
            x, y = pts[-1]
            parts.append(f'<text x="{sx(x) + 8:.1f}" y="{sy(y) + 4:.1f}" class="end-label">{_esc(name)} '
                         f'{_fmt(y, percent)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def grouped_bars(categories: list[str], groups: list[tuple[str, str, list[float]]], *, title: str,
                 percent: bool = True) -> str:
    """Horizontal grouped bars: one row per category, one bar per group (e.g. before / after)."""
    if not categories:
        return ""
    row_h = 14 * len(groups) + 18
    height = PAD_T + row_h * len(categories) + 30
    label_w = 150
    pw = W - label_w - 70
    hi = max([1.0] if percent else [max(v for _, _, vals in groups for v in vals) or 1.0])
    parts = [f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="{_esc(title)}" class="chart">']
    for i, cat in enumerate(categories):
        top = PAD_T + i * row_h
        parts.append(f'<text x="{label_w - 8}" y="{top + row_h / 2:.1f}" class="tick" text-anchor="end">'
                     f'{_esc(cat[:24])}</text>')
        for j, (name, var, values) in enumerate(groups):
            value = values[i]
            y = top + 4 + j * 14
            width = max(0.0, value / hi * pw)
            parts.append(f'<rect x="{label_w}" y="{y}" width="{max(width, 1.5):.1f}" height="12" rx="3" '
                         f'class="bar" style="fill:var({var})"/>')
            parts.append(f'<rect x="{label_w}" y="{y - 1}" width="{pw}" height="14" class="hit" '
                         f'data-tip="{_esc(cat)} · {_esc(name)}: {_fmt(value, percent)}"/>')
            parts.append(f'<text x="{label_w + width + 6:.1f}" y="{y + 10}" class="tick">{_fmt(value, percent)}</text>')
    parts.append("</svg>")
    return "".join(parts)
