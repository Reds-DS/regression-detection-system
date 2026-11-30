"""Compare an eval run against a baseline run (by default, the previous saved run)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from .models import Category
from .run_models import CategoryDelta, EvalRun, Flip, RunDiff


def load_run(path: Path) -> EvalRun:
    return EvalRun.model_validate_json(path.read_text(encoding="utf-8"))


def find_previous_run(results_dir: Path, before: datetime) -> tuple[Path, EvalRun] | None:
    """The most recent saved run that started before `before`. Unreadable files are skipped."""
    latest: tuple[Path, EvalRun] | None = None
    for path in results_dir.glob("*.json"):
        try:
            run = load_run(path)
        except (ValidationError, ValueError, OSError):
            continue
        if run.started_at < before and (latest is None or run.started_at > latest[1].started_at):
            latest = (path, run)
    return latest


def _delta(before: float | None, after: float | None, digits: int = 4) -> float | None:
    return None if before is None or after is None else round(after - before, digits)


def diff_runs(baseline: EvalRun, current: EvalRun, baseline_file: str) -> RunDiff:
    warnings = []
    for attr, label in [
        ("dataset_version", "dataset version"),
        ("model", "classifier model"),
        ("concurrency", "concurrency"),
        ("judge_model", "judge model"),
        ("judge_prompt_version", "judge prompt version"),
    ]:
        b, a = getattr(baseline, attr), getattr(current, attr)
        if b != a:
            warnings.append(f"{label} differs: {b} -> {a}")

    before = {r.id: r for r in baseline.results}
    after = {r.id: r for r in current.results}
    if only_before := sorted(before.keys() - after.keys()):
        warnings.append(f"cases only in baseline (not compared): {', '.join(only_before)}")
    if only_after := sorted(after.keys() - before.keys()):
        warnings.append(f"new cases (not compared): {', '.join(only_after)}")

    improvements, regressions = [], []
    for case_id, cur in after.items():
        prev = before.get(case_id)
        if prev is None or prev.passed == cur.passed:
            continue
        flip = Flip(id=case_id, choice=cur.choice, expected=cur.expected, alternative=cur.alternative,
                    before=prev.predicted, after=cur.predicted)
        (improvements if cur.passed else regressions).append(flip)

    by_category = {}
    for cat in Category:
        b, a = baseline.by_category.get(cat.value), current.by_category.get(cat.value)
        b_pass, a_pass = (b.pass_rate if b else None), (a.pass_rate if a else None)
        b_exact, a_exact = (b.exact_match_rate if b else None), (a.exact_match_rate if a else None)
        by_category[cat.value] = CategoryDelta(
            pass_rate_before=b_pass, pass_rate_after=a_pass, pass_rate_delta=_delta(b_pass, a_pass),
            exact_match_rate_before=b_exact, exact_match_rate_after=a_exact,
            exact_match_rate_delta=_delta(b_exact, a_exact),
        )

    return RunDiff(
        baseline_file=baseline_file,
        baseline_started_at=baseline.started_at,
        baseline_prompt_version=baseline.prompt_version,
        baseline_dataset_version=baseline.dataset_version,
        pass_rate_delta=_delta(baseline.overall.pass_rate, current.overall.pass_rate),
        exact_match_rate_delta=_delta(baseline.overall.exact_match_rate, current.overall.exact_match_rate),
        summary_score_delta=_delta(baseline.metrics.summary_score_mean, current.metrics.summary_score_mean, 2),
        by_category=by_category,
        improvements=improvements,
        regressions=regressions,
        warnings=warnings,
    )
