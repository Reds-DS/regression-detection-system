"""CI gate for prompt changes.

Compares a PR's eval run with a baseline run, writes a Markdown summary for the PR comment and
the HTML report, and exits with code 1 when critical regressions are found (which fails the CI
check and, with branch protection, blocks the merge).

Critical (blocks the merge):
  1. The pass rate dropped by more than --max-drop (default 5 points) vs the baseline.
  2. A case of a critical difficulty (default: easy) passed in the baseline and fails now.
  3. The classifier returned no valid output for a case (model error or invalid JSON).
Warnings (shown, not blocking): other regressions, a lower summary score, settings that differ.

    python -m email_classifier.ci --run pr.json --baseline base.json --summary summary.md --report report.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel

from .diff import diff_runs, load_run
from .report import build_report, fmt
from .run_models import EvalRun, Flip, RunDiff

DEFAULT_MAX_DROP = 0.05
DEFAULT_CRITICAL_DIFFICULTIES = ["easy"]
COMMENT_MARKER = "<!-- prompt-eval-summary -->"  # lets the workflow find and update its own comment


class GateResult(BaseModel):
    passed: bool
    critical: list[str]
    warnings: list[str]


def evaluate_gate(baseline: EvalRun, run: EvalRun, diff: RunDiff, *, max_drop: float = DEFAULT_MAX_DROP,
                  critical_difficulties: list[str] = DEFAULT_CRITICAL_DIFFICULTIES) -> GateResult:
    difficulty = {r.id: r.difficulty for r in run.results}
    critical, warnings = [], []

    if diff.pass_rate_delta is not None and diff.pass_rate_delta < -max_drop - 1e-9:
        critical.append(f"Pass rate dropped {abs(diff.pass_rate_delta) * 100:.1f} points vs the baseline "
                        f"(limit: {max_drop * 100:.0f} points).")
    critical_regs = [f for f in diff.regressions if difficulty.get(f.id) in critical_difficulties]
    if critical_regs:
        critical.append(f"{len(critical_regs)} regression(s) on {'/'.join(critical_difficulties)} cases: "
                        + ", ".join(f.id for f in critical_regs) + ".")
    errors = [r.id for r in run.results if r.error]
    if errors:
        critical.append(f"The classifier returned no valid output for {len(errors)} case(s): "
                        + ", ".join(errors) + ".")

    other_regs = [f for f in diff.regressions if f not in critical_regs]
    if other_regs:
        warnings.append(f"{len(other_regs)} regression(s) on other cases: " + ", ".join(f.id for f in other_regs) + ".")
    if diff.summary_score_delta is not None and diff.summary_score_delta < 0:
        warnings.append(f"Summary score (LLM judge) changed by {diff.summary_score_delta:+.2f}.")
    warnings.extend(f"Runs not fully comparable: {w}." for w in diff.warnings)
    return GateResult(passed=not critical, critical=critical, warnings=warnings)


def _change(base, cur, kind: str) -> str:
    if base is None or cur is None:
        return "—"
    d = cur - base
    if abs(d) < 1e-9:
        return "no change"
    return f"{d * 100:+.1f} pts" if kind == "pct" else f"{d:+.2f}"


def _flip_rows(flips: list[Flip], run: EvalRun) -> str:
    difficulty = {r.id: r.difficulty for r in run.results}
    rows = ["| Case | Difficulty | Expected | Baseline | This PR |", "|---|---|---|---|---|"]
    for f in flips:
        expected = f.expected.value + (f" (or {f.alternative.value})" if f.alternative else "")
        before = f.before.value if f.before else "error"
        after = f.after.value if f.after else "error"
        rows.append(f"| `{f.id}` | {difficulty.get(f.id, '')} | {expected} | {before} | {after} |")
    return "\n".join(rows)


def build_summary(baseline: EvalRun, run: EvalRun, diff: RunDiff, gate: GateResult,
                  report_url: str | None = None) -> str:
    status = ("## ✅ Prompt eval passed" if gate.passed
              else "## ❌ Prompt eval failed: critical regressions (merge blocked)")
    lines = [COMMENT_MARKER, status, "",
             f"**This PR:** prompt `{run.prompt_version}` · dataset `{run.dataset_version}` · `{run.model}`  ",
             f"**Baseline:** prompt `{baseline.prompt_version}` · dataset `{baseline.dataset_version}` · "
             f"`{baseline.model}` (base branch)", "",
             "| Metric | Baseline | This PR | Change |", "|---|---:|---:|---:|"]
    metrics = [("Pass rate", baseline.overall.pass_rate, run.overall.pass_rate, "pct"),
               ("Exact match", baseline.overall.exact_match_rate, run.overall.exact_match_rate, "pct"),
               ("Summary score (judge)", baseline.metrics.summary_score_mean, run.metrics.summary_score_mean, "score")]
    for cat, score in run.by_category.items():
        b = baseline.by_category.get(cat)
        metrics.append((f"Pass rate · {cat}", b.pass_rate if b else None, score.pass_rate, "pct"))
    for label, b, c, kind in metrics:
        lines.append(f"| {label} | {fmt(b, kind)} | {fmt(c, kind)} | {_change(b, c, kind)} |")

    if gate.critical:
        lines += ["", "### Critical (blocking)"] + [f"- {c}" for c in gate.critical]
    if gate.warnings:
        lines += ["", "### Warnings (not blocking)"] + [f"- {w}" for w in gate.warnings]
    lines += ["", f"### Regressions: passed in baseline, fail now ({len(diff.regressions)})"]
    lines.append(_flip_rows(diff.regressions, run) if diff.regressions else "None.")
    if diff.improvements:
        lines += ["", f"<details><summary>Improvements: failed in baseline, pass now ({len(diff.improvements)})"
                      "</summary>", "", _flip_rows(diff.improvements, run), "", "</details>"]
    if report_url:
        lines += ["", f"Full HTML report: download the **prompt-eval-report** artifact from the "
                      f"[workflow run]({report_url})."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="CI gate: compare a PR eval run with a baseline run.")
    parser.add_argument("--run", type=Path, required=True, help="results file of the PR run")
    parser.add_argument("--baseline", type=Path, required=True, help="results file of the baseline run")
    parser.add_argument("--summary", type=Path, required=True, help="Markdown file to write (PR comment)")
    parser.add_argument("--report", type=Path, help="HTML report file to write")
    parser.add_argument("--report-url", help="link to the CI run, shown in the comment")
    parser.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP,
                        help="block when the pass rate drops more than this (0.05 = 5 points)")
    parser.add_argument("--critical-difficulty", action="append", choices=["easy", "average", "difficult"],
                        help="block on any regression at this difficulty (repeatable; default: easy)")
    args = parser.parse_args()

    baseline, run = load_run(args.baseline), load_run(args.run)
    diff = diff_runs(baseline, run, baseline_file=args.baseline.name)
    gate = evaluate_gate(baseline, run, diff, max_drop=args.max_drop,
                         critical_difficulties=args.critical_difficulty or DEFAULT_CRITICAL_DIFFICULTIES)

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(build_summary(baseline, run, diff, gate, args.report_url), encoding="utf-8")
    if args.report:
        # Trend charts use the runs in the same folder as the PR run (in CI: the baseline and the PR run).
        page = build_report(args.run, args.baseline, baseline_source="Base branch, evaluated in this CI run",
                            results_dir=args.run.parent)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(page, encoding="utf-8")

    print("PASSED" if gate.passed else "FAILED: critical regressions")
    for c in gate.critical:
        print(f"  critical: {c}")
    for w in gate.warnings:
        print(f"  warning:  {w}")
    sys.exit(0 if gate.passed else 1)


if __name__ == "__main__":
    main()
