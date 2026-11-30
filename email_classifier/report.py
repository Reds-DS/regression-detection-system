"""HTML report for an eval run: metadata, scorecard vs. a confirmed baseline, regressed cases
side by side, score trends over the last 10 runs, and slow-drift detection.

CLI:
    python -m email_classifier.report                       # latest run; asks you to confirm the baseline
    python -m email_classifier.report --baseline <file> --pin   # choose a baseline and pin it for next time
    python -m email_classifier.report --run <file> --yes        # non-interactive (baseline already agreed)

Baseline resolution: --baseline, else the pinned baseline (evals/baseline.yaml), else the run
before the reported one. The report is only written after you confirm the baseline (or pass --yes).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from .baseline import BASELINE_FILE, get_pinned_baseline, pin_baseline
from .dataset import load_dataset
from .diff import diff_runs, load_run
from .drift import (DEFAULT_MAX_DROP, DEFAULT_THRESHOLD, DEFAULT_WINDOW, DriftReport, Metric, detect_drift,
                    load_history, metric_value)
from .evaluate import RESULTS_DIR
from .run_models import EvalRun, Flip, RunDiff, SampleResult

REPORTS_DIR = RESULTS_DIR.parent / "reports"
TREND_RUNS = 10
METRIC_COLOR = {"pass_rate": "series-1", "exact_match_rate": "series-2", "summary_score": "series-3"}
METRIC_LABEL = {"pass_rate": "Pass rate", "exact_match_rate": "Exact match", "summary_score": "Summary score (÷5)"}


# --- formatting -----------------------------------------------------------------

def esc(value) -> str:
    return "—" if value is None else html.escape(str(value))


def fmt(value, kind: str) -> str:
    if value is None:
        return "—"
    return {"pct": f"{value:.1%}", "score": f"{value:.2f} / 5", "seconds": f"{value:.1f} s",
            "tokens": f"{value:,}"}[kind]


def fmt_delta(delta: float, kind: str) -> str:
    return {"pct": f"{delta * 100:+.1f} pts", "score": f"{delta:+.2f}", "seconds": f"{delta:+.1f} s",
            "tokens": f"{delta:+,}"}[kind]


def fmt_time(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def run_label(run: EvalRun) -> tuple[str, str]:
    return (f"prompt {run.prompt_version}", run.started_at.strftime("%m-%d %H:%M"))


def delta_cell(base, cur, kind: str, higher_is_better: bool) -> str:
    if base is None or cur is None:
        return '<td class="num">—</td>'
    d = cur - base
    if abs(d) < 1e-9:
        return '<td class="num"><span class="delta same">no change</span></td>'
    better = (d > 0) == higher_is_better
    arrow = "▲" if d > 0 else "▼"
    cls, word = ("good", "better") if better else ("bad", "worse")
    return f'<td class="num"><span class="delta {cls}">{arrow} {fmt_delta(d, kind)} <small>{word}</small></span></td>'


# --- sections -------------------------------------------------------------------

def meta_section(run: EvalRun, run_file: str, baseline: EvalRun, baseline_file: str, baseline_source: str) -> str:
    def rows(r: EvalRun, file: str) -> str:
        judge = f"{esc(r.judge_model)} (prompt {esc(r.judge_prompt_version)})" if r.judge_model else "not run"
        items = [("Prompt version", r.prompt_version), ("Dataset version", r.dataset_version),
                 ("Model", r.model), ("Timestamp", fmt_time(r.started_at)),
                 ("Concurrency", r.concurrency), ("Duration", f"{r.duration_s:.0f} s"), ("Results file", file)]
        out = "".join(f"<dt>{k}</dt><dd>{esc(v)}</dd>" for k, v in items)
        return out + f"<dt>Judge</dt><dd>{judge}</dd>"

    return f"""
<section class="meta">
  <div class="card"><h2>This run</h2><dl>{rows(run, run_file)}</dl></div>
  <div class="card"><h2>Baseline</h2><p class="muted">{esc(baseline_source)}</p><dl>{rows(baseline, baseline_file)}</dl></div>
</section>"""


def status_item(level: str, icon: str, title: str, body: str) -> str:
    return (f'<div class="status {level}"><span class="icon" aria-hidden="true">{icon}</span>'
            f'<div><strong>{title}</strong><div>{body}</div></div></div>')


def alerts_section(diff: RunDiff, drift: DriftReport, run_file: str) -> str:
    items = []
    current_point = next((p for p in drift.points if p.file == run_file), None)
    if current_point and current_point.run_alert:
        items.append(status_item(
            "critical", "✕", "Per-run alert",
            f"{esc(METRIC_LABEL[drift.metric])} dropped {abs(current_point.change) * 100:.1f} points vs the previous "
            f"run (alert above {drift.max_drop * 100:.0f} points)."))
    if diff.regressions:
        items.append(status_item("serious", "!", f"{len(diff.regressions)} regression(s) vs baseline",
                                 "Cases that passed in the baseline and fail now are listed below."))
    drift_level = {"ok": ("good", "✓", "No drift"),
                   "slow_drift": ("warning", "⚠", "Slow drift"),
                   "below_threshold_alerted": ("serious", "!", "Below drift threshold (already alerted)"),
                   "insufficient_data": ("info", "i", "Drift check: not enough runs yet")}[drift.status]
    items.append(status_item(*drift_level, esc(drift.message)))
    if not diff.regressions and not (current_point and current_point.run_alert):
        items.insert(0, status_item("good", "✓", "No regressions vs baseline", "Every case that passed still passes."))
    for w in diff.warnings:
        items.append(status_item("info", "i", "Runs not fully comparable", esc(w)))
    return f'<section><h2>Alerts</h2><div class="statuses">{"".join(items)}</div></section>'


def scorecard_section(base: EvalRun, cur: EvalRun) -> str:
    bm, cm = base.metrics, cur.metrics
    judge_tokens = lambda m: (m.judge_input_tokens_total + m.judge_output_tokens_total) or None  # noqa: E731
    rows = [
        ("Pass rate", base.overall.pass_rate, cur.overall.pass_rate, "pct", True),
        ("Exact match", base.overall.exact_match_rate, cur.overall.exact_match_rate, "pct", True),
        ("Summary score (LLM judge)", bm.summary_score_mean, cm.summary_score_mean, "score", True),
        ("Mean latency per request", bm.latency_mean_s, cm.latency_mean_s, "seconds", False),
        ("p95 latency", bm.latency_p95_s, cm.latency_p95_s, "seconds", False),
        ("Classifier input tokens", bm.input_tokens_total, cm.input_tokens_total, "tokens", False),
        ("Classifier output tokens", bm.output_tokens_total, cm.output_tokens_total, "tokens", False),
        ("Judge tokens (in + out)", judge_tokens(bm), judge_tokens(cm), "tokens", False),
    ]
    for cat in cur.by_category:
        b, c = base.by_category.get(cat), cur.by_category[cat]
        rows.append((f"Pass rate · {cat} ({c.total} cases)", b.pass_rate if b else None, c.pass_rate, "pct", True))

    body = "".join(
        f'<tr><th scope="row">{esc(label)}</th><td class="num">{fmt(b, kind)}</td>'
        f'<td class="num"><strong>{fmt(c, kind)}</strong></td>{delta_cell(b, c, kind, hib)}</tr>'
        for label, b, c, kind, hib in rows)
    return f"""
<section><h2>Scorecard: this run vs baseline</h2>
<div class="table-wrap"><table class="scorecard">
<thead><tr><th scope="col">Metric</th><th scope="col" class="num">Baseline</th>
<th scope="col" class="num">This run</th><th scope="col" class="num">Change</th></tr></thead>
<tbody>{body}</tbody></table></div>
<p class="muted">Pass = expected or alternative category. Exact match = expected category only.
Latency is measured per request by the eval runner and includes queueing when concurrency &gt; 1.</p>
</section>"""


def output_cell(r: SampleResult | None) -> str:
    if r is None:
        return "<td>—</td>"
    if r.predicted is None:
        verdict = '<span class="verdict fail">ERROR</span>'
        category = f'<div class="error">{esc(r.error)}</div>'
    else:
        verdict = f'<span class="verdict {"pass" if r.passed else "fail"}">{"PASS" if r.passed else "FAIL"}</span>'
        category = f'<span class="category">{esc(r.predicted.value)}</span>'
    score = ""
    if r.summary_score is not None:
        score = (f'<details class="judge"><summary>Judge: {r.summary_score}/5</summary>'
                 f'<p>{esc(r.summary_reasoning)}</p></details>')
    elif r.judge_error:
        score = f'<div class="muted">Judge error: {esc(r.judge_error)}</div>'
    summary = f'<p class="summary">{esc(r.summary)}</p>' if r.summary else ""
    return f"<td>{verdict} {category}{summary}{score}</td>"


def cases_section(title: str, empty: str, flips: list[Flip], base: EvalRun, cur: EvalRun,
                  emails: dict[str, str]) -> str:
    if not flips:
        return f'<section><h2>{title}</h2><p class="muted">{empty}</p></section>'
    before = {r.id: r for r in base.results}
    after = {r.id: r for r in cur.results}
    rows = []
    for f in flips:
        expected = esc(f.expected.value) + (f' <span class="muted">or {esc(f.alternative.value)}</span>'
                                            if f.alternative else "")
        email = emails.get(f.id)
        email_html = f'<details><summary>Email</summary><pre>{esc(email)}</pre></details>' if email else ""
        case = after[f.id]
        rows.append(f'<tr><td><strong>{esc(f.id)}</strong><div class="muted">{esc(case.difficulty)} · '
                    f'{esc(case.choice)}</div>{email_html}</td><td>{expected}</td>'
                    f'{output_cell(before.get(f.id))}{output_cell(case)}</tr>')
    return f"""
<section><h2>{title} ({len(flips)})</h2>
<div class="table-wrap"><table class="cases">
<thead><tr><th scope="col">Case</th><th scope="col">Expected</th>
<th scope="col">Baseline output</th><th scope="col">This run output</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></section>"""


# --- charts (inline SVG + small hover script) -----------------------------------

def line_chart(chart_id: str, title: str, subtitle: str, labels: list[tuple[str, str]], series: list[dict],
               reference: tuple[float, str] | None = None, notes: list[str | None] | None = None) -> str:
    """series: [{"name", "color" (CSS var name), "values" (0-1 or None), "style": "line+dots" | "dots" | "line"}]"""
    W, H, ML, MR, MT, MB = 720, 280, 48, 60, 20, 52
    pw, ph = W - ML - MR, H - MT - MB
    n = len(labels)
    xs = [ML + pw / 2] if n == 1 else [ML + i * pw / (n - 1) for i in range(n)]

    # Zoom the y-axis to the data (scores cluster near the top): bottom = lowest value or
    # threshold minus a margin, rounded down to 5 points, showing at least a 10-point range.
    shown = [v for s in series for v in s["values"] if v is not None] + ([reference[0]] if reference else [])
    lo = max(min(min(shown, default=0) - 0.02, 0.9), 0.0)
    step = 0.05 if 1 - lo <= 0.3 else 0.10 if 1 - lo <= 0.6 else 0.25  # clean ticks: 5, 10 or 25 points
    lo = math.floor(round(lo / step, 6)) * step

    def y(v: float) -> float:
        return MT + ph * (1 - (v - lo) / (1 - lo))

    parts = []
    for k in range(round((1 - lo) / step) + 1):
        t = lo + k * step
        cls = "axis" if k == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>')
        parts.append(f'<text class="tick" x="{ML - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t:.0%}</text>')
    for x, (line1, line2) in zip(xs, labels):
        parts.append(f'<text class="tick" x="{x:.1f}" y="{MT + ph + 18}" text-anchor="middle">'
                     f'<tspan x="{x:.1f}">{esc(line1)}</tspan><tspan x="{x:.1f}" dy="14">{esc(line2)}</tspan></text>')
    if reference:
        rv, rlabel = reference
        parts.append(f'<line class="ref" x1="{ML}" x2="{W - MR}" y1="{y(rv):.1f}" y2="{y(rv):.1f}"/>')
        # label on the left: a moving average only exists from the window's last run onward, i.e. on the right
        parts.append(f'<text class="ref-label" x="{ML + 4}" y="{y(rv) - 6:.1f}">{esc(rlabel)}</text>')

    ends = []
    for s in series:
        color, style = s["color"], s.get("style", "line+dots")
        pts = [(xs[i], y(v), v) for i, v in enumerate(s["values"]) if v is not None]
        if not pts:
            continue
        if style in ("line", "line+dots"):
            segment: list[tuple[float, float]] = []
            for i, v in enumerate(s["values"] + [None]):
                if v is not None:
                    segment.append((xs[i], y(v)))
                    continue
                if len(segment) >= 2:
                    d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in segment)
                    parts.append(f'<path class="series-line" d="{d}" style="stroke:var(--{color})"/>')
                segment = []
        dots = pts if style in ("dots", "line+dots") else pts[-1:]  # a plain line keeps only its end-dot
        for px, py, _ in dots:
            parts.append(f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4" style="fill:var(--{color})"/>')
        ends.append((pts[-1][0], pts[-1][1], f"{pts[-1][2]:.0%}"))

    ys = sorted(e[1] for e in ends)
    if all(b - a >= 14 for a, b in zip(ys, ys[1:])):  # direct end labels only when they don't collide
        for ex, ey, text in ends:
            parts.append(f'<text class="end-label" x="{ex + 8:.1f}" y="{ey + 4:.1f}">{esc(text)}</text>')

    parts.append(f'<line class="xhair" x1="0" x2="0" y1="{MT}" y2="{MT + ph}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{ML - 16}" y="0" width="{pw + 32}" height="{H}"/>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" tabindex="0" aria-label="{esc(title)}. '
           f'Use arrow keys to step through runs.">{"".join(parts)}</svg>')

    legend = ""
    if len(series) >= 2:
        keys = "".join(
            f'<li><span class="key-{"dot" if s.get("style") == "dots" else "line"}" '
            f'style="background:var(--{s["color"]})"></span>{esc(s["name"])}</li>' for s in series)
        legend = f'<ul class="legend">{keys}</ul>'

    head = "".join(f'<th scope="col" class="num">{esc(s["name"])}</th>' for s in series)
    note_head = '<th scope="col">Note</th>' if notes else ""
    body = "".join(
        f'<tr><th scope="row">{esc(" · ".join(labels[i]))}</th>'
        + "".join(f'<td class="num">{fmt(s["values"][i], "pct")}</td>' for s in series)
        + (f"<td>{esc(notes[i]) if notes[i] else ''}</td>" if notes else "") + "</tr>"
        for i in range(n))
    table = (f'<details class="table-view"><summary>Table view</summary><div class="table-wrap"><table>'
             f'<thead><tr><th scope="col">Run</th>{head}{note_head}</tr></thead><tbody>{body}</tbody>'
             f'</table></div></details>')

    data = {"width": W, "xs": xs, "labels": labels, "notes": notes or [],
            "series": [{"name": s["name"], "color": s["color"], "values": s["values"],
                        "key": "dot" if s.get("style") == "dots" else "line"} for s in series]}
    data_json = json.dumps(data).replace("</", "<\\/")
    return (f'<figure class="chart" id="{chart_id}"><figcaption><strong>{esc(title)}</strong>'
            f'<span class="muted">{esc(subtitle)}</span></figcaption>{legend}'
            f'<div class="plot">{svg}<div class="tooltip" hidden></div></div>{table}'
            f'<script type="application/json" class="chart-data">{data_json}</script></figure>')


def trends_section(history: list[tuple[Path, EvalRun]], drift: DriftReport) -> str:
    recent = history[-TREND_RUNS:]
    labels = [run_label(r) for _, r in recent]
    scores = line_chart(
        "trend-scores", f"Scores over the last {len(recent)} run(s)",
        f"Dataset {drift.dataset_version}. Summary score is the 1–5 judge score divided by 5.",
        labels,
        [{"name": METRIC_LABEL[m], "color": METRIC_COLOR[m], "values": [metric_value(r, m) for _, r in recent]}
         for m in ("pass_rate", "exact_match_rate", "summary_score")],
    )

    points = drift.points[-TREND_RUNS:]
    if points:
        notes = [f"Per-run alert: {p.change * 100:+.1f} pts vs previous run" if p.run_alert else None
                 for p in points]
        drift_chart = line_chart(
            "trend-drift", f"Drift: {drift.window}-run moving average of {METRIC_LABEL[drift.metric].lower()}",
            f"Slow drift fires when the moving average is below {drift.threshold:.0%} and no run in the window "
            f"dropped more than {drift.max_drop * 100:.0f} points from the run before it.",
            [(f"prompt {p.prompt_version}", p.started_at.strftime("%m-%d %H:%M")) for p in points],
            [{"name": f"{METRIC_LABEL[drift.metric]} per run", "color": METRIC_COLOR[drift.metric],
              "values": [p.value for p in points], "style": "dots"},
             {"name": f"{drift.window}-run moving average", "color": METRIC_COLOR[drift.metric],
              "values": [p.moving_average for p in points], "style": "line"}],
            reference=(drift.threshold, f"{drift.threshold:.0%} drift threshold"),
            notes=notes if any(notes) else None,
        )
    else:
        drift_chart = '<p class="muted">No runs with this metric yet.</p>'
    return f'<section><h2>Trends</h2>{scores}{drift_chart}</section>'


# --- page -----------------------------------------------------------------------

CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink-2:#666666;--grid:#e7e7e7;
--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;
--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;--info:#666666;
--good-text:#006c10;--bad-text:#b92b2c}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--page:#0b0b0b;
--surface:#191919;--ink:#efefef;--ink-2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--info:#9c9c9c;--good-text:#53c556;--bad-text:#eb6263}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink-2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;
--series-3:#00a888;--info:#9c9c9c;--good-text:#53c556;--bad-text:#eb6263}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:0 0 12px}section{margin-top:32px}
.muted{color:var(--ink-2)}small{font-size:12px}
.card,.chart,.table-wrap,.status{background:var(--surface);border:1px solid var(--border);border-radius:8px}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.card{padding:16px}.card p{margin:0 0 8px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:0}dt{color:var(--ink-2)}
dd{margin:0;overflow-wrap:anywhere}
.statuses{display:grid;gap:8px}
.status{display:flex;gap:12px;align-items:flex-start;padding:12px 16px;border-left:4px solid var(--info)}
.status .icon{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;
font-size:13px;font-weight:700;background:var(--info);color:#fff}
.status.good{border-left-color:var(--good)}.status.good .icon{background:var(--good)}
.status.warning{border-left-color:var(--warning)}.status.warning .icon{background:var(--warning);color:#0b0b0b}
.status.serious{border-left-color:var(--serious)}.status.serious .icon{background:var(--serious)}
.status.critical{border-left-color:var(--critical)}.status.critical .icon{background:var(--critical)}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--grid);vertical-align:top}
thead th{color:var(--ink-2);font-weight:600;font-size:13px}
tbody tr:last-child>*{border-bottom:0}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th[scope=row]{font-weight:400}
.delta.good{color:var(--good-text)}.delta.bad{color:var(--bad-text)}.delta.same{color:var(--ink-2)}
.cases td{min-width:180px}.cases td:first-child{min-width:220px}
.verdict{display:inline-block;font-size:12px;font-weight:700;padding:1px 6px;border-radius:4px;
border:1px solid currentColor}
.verdict.pass{color:var(--good-text)}.verdict.fail{color:var(--bad-text)}
.category{font-weight:600}.summary{margin:6px 0}.error{color:var(--bad-text);overflow-wrap:anywhere}
pre{white-space:pre-wrap;font:13px/1.45 ui-monospace,Consolas,monospace;background:var(--page);
padding:8px;border-radius:6px;margin:6px 0 0}
details summary{cursor:pointer;color:var(--ink-2);font-size:13px}
.chart{margin:0 0 16px;padding:16px}
.chart figcaption{display:flex;flex-direction:column;gap:2px;margin-bottom:8px}
.legend{list-style:none;display:flex;flex-wrap:wrap;gap:4px 16px;margin:0 0 8px;padding:0;color:var(--ink-2);font-size:13px}
.legend li{display:flex;align-items:center;gap:6px}
.key-line{display:inline-block;width:16px;height:2px;border-radius:1px}
.key-dot{display:inline-block;width:8px;height:8px;border-radius:50%}
.plot{position:relative;overflow-x:auto}
svg{display:block;width:100%;min-width:540px;height:auto;overflow:visible}
svg:focus-visible{outline:2px solid var(--series-1);outline-offset:4px;border-radius:4px}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.ref{stroke:var(--ink-2);stroke-width:1.5}.ref-label{fill:var(--ink-2);font-size:12px}
.tick{fill:var(--ink-2);font-size:11px;font-variant-numeric:tabular-nums}
.end-label{fill:var(--ink);font-size:12px;font-weight:600}
.series-line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.dot{stroke:var(--surface);stroke-width:2}
.xhair{stroke:var(--axis);stroke-width:1}
.hit{fill:transparent;cursor:crosshair}
.tooltip{position:absolute;top:8px;min-width:180px;max-width:260px;padding:8px 10px;background:var(--surface);
border:1px solid var(--border);border-radius:6px;box-shadow:0 4px 16px rgba(0,0,0,.12);font-size:13px;pointer-events:none}
.tip-title{color:var(--ink-2);margin-bottom:4px}
.tip-row{display:flex;align-items:center;gap:8px}.tip-row strong{min-width:52px}
.tip-row span:last-child{color:var(--ink-2)}
.tip-note{margin-top:6px;color:var(--bad-text)}
.table-view{margin-top:8px}.table-view table{font-size:13px}
footer{margin-top:40px;font-size:13px}
"""

JS = """
for (const fig of document.querySelectorAll('figure.chart')) {
  const d = JSON.parse(fig.querySelector('.chart-data').textContent);
  const svg = fig.querySelector('svg'), hit = svg.querySelector('.hit');
  const xh = svg.querySelector('.xhair'), tip = fig.querySelector('.tooltip');
  let cur = d.xs.length - 1;
  const plot = fig.querySelector('.plot');
  plot.scrollLeft = plot.scrollWidth;  // on narrow screens, open on the most recent runs
  const pct =v => v == null ? '—' : (v * 100).toFixed(1) + '%';
  function show(i) {
    cur = i;
    xh.setAttribute('x1', d.xs[i]); xh.setAttribute('x2', d.xs[i]); xh.setAttribute('visibility', 'visible');
    tip.replaceChildren();
    const title = document.createElement('div'); title.className = 'tip-title';
    title.textContent = d.labels[i].join(' · '); tip.append(title);
    for (const s of d.series) {
      const row = document.createElement('div'); row.className = 'tip-row';
      const key = document.createElement('span'); key.className = 'key-' + s.key;
      key.style.background = 'var(--' + s.color + ')';
      const val = document.createElement('strong'); val.textContent = pct(s.values[i]);
      const name = document.createElement('span'); name.textContent = s.name;
      row.append(key, val, name); tip.append(row);
    }
    if (d.notes[i]) { const n = document.createElement('div'); n.className = 'tip-note'; n.textContent = d.notes[i]; tip.append(n); }
    tip.hidden = false;
    const r = svg.getBoundingClientRect(), scale = r.width / d.width, x = d.xs[i] * scale;
    let left = x + 12;
    if (left + tip.offsetWidth > r.width) left = x - tip.offsetWidth - 12;
    tip.style.left = Math.max(0, left) + 'px';
  }
  function hide() { xh.setAttribute('visibility', 'hidden'); tip.hidden = true; }
  hit.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * d.width / r.width;
    let best = 0;
    d.xs.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(d.xs[best] - x)) best = i; });
    show(best);
  });
  hit.addEventListener('pointerleave', hide);
  svg.addEventListener('focus', () => show(cur));
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft' && cur > 0) { show(cur - 1); e.preventDefault(); }
    else if (e.key === 'ArrowRight' && cur < d.xs.length - 1) { show(cur + 1); e.preventDefault(); }
    else if (e.key === 'Escape') hide();
  });
}
"""


def build_report(
    run_path: Path,
    baseline_path: Path,
    *,
    baseline_source: str,
    results_dir: Path = RESULTS_DIR,
    drift_metric: Metric = "pass_rate",
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
    max_drop: float = DEFAULT_MAX_DROP,
) -> str:
    run, baseline = load_run(run_path), load_run(baseline_path)
    diff = diff_runs(baseline, run, baseline_file=baseline_path.name)
    if run_path.resolve() == baseline_path.resolve():
        diff.warnings.insert(0, "the baseline is this same run, so every change is zero")
    history = load_history(results_dir, dataset_version=run.dataset_version, up_to=run.started_at)
    drift = detect_drift(history, metric=drift_metric, window=window, threshold=threshold, max_drop=max_drop)
    try:
        emails = {s.id: s.email for s in load_dataset(run.dataset_version).samples}
    except FileNotFoundError:
        emails = {}

    body = "".join([
        meta_section(run, run_path.name, baseline, baseline_path.name, baseline_source),
        alerts_section(diff, drift, run_path.name),
        scorecard_section(baseline, run),
        cases_section("Regressions: passed in baseline, fail now", "No regressions: every case that passed in "
                      "the baseline still passes.", diff.regressions, baseline, run, emails),
        cases_section("Improvements: failed in baseline, pass now", "No improvements.", diff.improvements,
                      baseline, run, emails),
        trends_section(history, drift),
    ])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eval report</title><style>{CSS}</style></head>
<body><main>
<header><h1>Eval report</h1>
<p class="muted">Prompt {esc(run.prompt_version)} · {esc(run.model)} · {fmt_time(run.started_at)}
· compared with baseline prompt {esc(baseline.prompt_version)} ({fmt_time(baseline.started_at)})</p></header>
{body}
<footer class="muted"><p><strong>Definitions.</strong> Pass: the predicted category is the expected or the
alternative category. Exact match: expected category only. Regression: passed in the baseline, fails in this
run. Per-run alert: {esc(METRIC_LABEL[drift_metric].lower())} dropped more than {max_drop * 100:.0f} points from
the previous run. Slow drift: the {window}-run moving average is below {threshold:.0%} while no run in that
window raised a per-run alert. Trends include runs on dataset {esc(run.dataset_version)} only.</p></footer>
</main><script>{JS}</script></body></html>"""


# --- CLI ------------------------------------------------------------------------

def _describe(path: Path, run: EvalRun) -> str:
    return (f"{path.name}\n    prompt {run.prompt_version} | dataset {run.dataset_version} | {run.model} | "
            f"{fmt_time(run.started_at)} | pass rate {fmt(run.overall.pass_rate, 'pct')} | "
            f"summary score {fmt(run.metrics.summary_score_mean, 'score')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an HTML report for an eval run.")
    parser.add_argument("--run", type=Path, help="results file to report on (default: latest run)")
    parser.add_argument("--baseline", type=Path, help="results file to compare with")
    parser.add_argument("--pin", action="store_true", help=f"save the confirmed baseline to {BASELINE_FILE.name}")
    parser.add_argument("--yes", action="store_true", help="don't ask to confirm the baseline")
    parser.add_argument("--out", type=Path, help="output HTML path (default: evals/reports/report__<run>.html)")
    parser.add_argument("--open", action="store_true", help="open the report in the browser")
    parser.add_argument("--drift-metric", choices=["pass_rate", "exact_match_rate", "summary_score"],
                        default="pass_rate")
    parser.add_argument("--drift-window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--drift-threshold", type=float, default=DEFAULT_THRESHOLD, help="e.g. 0.9 for 90%%")
    parser.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP,
                        help="per-run alert when the score drops more than this vs the previous run (0.05 = 5 pts)")
    args = parser.parse_args()

    history = load_history(RESULTS_DIR)
    if not history:
        parser.error(f"no saved runs in {RESULTS_DIR}; run python -m email_classifier.evaluate first")
    if args.run:
        run_path, run = args.run, load_run(args.run)
    else:
        run_path, run = history[-1]

    if args.baseline:
        baseline_path, source = args.baseline, "Chosen with --baseline"
    elif pinned := get_pinned_baseline():
        baseline_path = RESULTS_DIR / pinned.results_file
        source = f"Pinned baseline, confirmed {fmt_time(pinned.confirmed_at)}"
        if not baseline_path.exists():
            parser.error(f"pinned baseline {baseline_path} no longer exists; choose one with --baseline <file> --pin")
    else:
        earlier = [(p, r) for p, r in history if r.started_at < run.started_at]
        if not earlier:
            parser.error("no baseline: there is no earlier run and none is pinned. Pass --baseline <file> "
                         "(it may be this same run, to create a first report).")
        baseline_path, source = earlier[-1][0], "Previous run (not pinned)"
    baseline = load_run(baseline_path)

    print(f"Report for:\n  {_describe(run_path, run)}")
    print(f"Baseline ({source}):\n  {_describe(baseline_path, baseline)}")
    if not args.yes:
        if not sys.stdin.isatty():
            parser.error("the baseline must be confirmed: run interactively, or pass --yes")
        if input("Use this run as the baseline? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled. Recent runs you can pass with --baseline:")
            for p, r in history[-TREND_RUNS:]:
                print(f"  {_describe(p, r)}")
            sys.exit(1)
    if args.pin:
        pin_baseline(baseline_path)
        print(f"Pinned {baseline_path.name} as the baseline in {BASELINE_FILE}")
        source = "Pinned baseline, confirmed just now"

    report = build_report(run_path, baseline_path, baseline_source=source, drift_metric=args.drift_metric,
                          window=args.drift_window, threshold=args.drift_threshold, max_drop=args.max_drop)
    out = args.out or REPORTS_DIR / f"report__{run_path.stem}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"Report written to {out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
