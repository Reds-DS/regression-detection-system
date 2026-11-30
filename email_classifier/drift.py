"""Drift detection: catch gradual degradation that per-run checks miss.

Per-run alert: a run's score dropped by more than `max_drop` (default 5 points) compared
with the previous run. This catches sudden breaks, but not a slow slide of 1-2 points per run.

Slow drift: the moving average of the last `window` runs (default 7) is below `threshold`
(default 90%) AND no run in that window triggered a per-run alert. If a run in the window
did alert, the drop was already flagged, so the status is "below_threshold_alerted" instead.

Only runs on the same dataset version are compared: scores on different datasets aren't
on the same scale.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from .run_models import EvalRun

DEFAULT_WINDOW = 7
DEFAULT_THRESHOLD = 0.90
DEFAULT_MAX_DROP = 0.05

Metric = Literal["pass_rate", "exact_match_rate", "summary_score"]
Status = Literal["insufficient_data", "ok", "slow_drift", "below_threshold_alerted"]


def metric_value(run: EvalRun, metric: Metric) -> float | None:
    """The run's score for `metric`, as a fraction 0-1 (summary score 1-5 is divided by 5)."""
    if metric == "pass_rate":
        return run.overall.pass_rate
    if metric == "exact_match_rate":
        return run.overall.exact_match_rate
    mean = run.metrics.summary_score_mean
    return None if mean is None else round(mean / 5, 4)


class RunPoint(BaseModel):
    file: str
    started_at: datetime
    prompt_version: str
    model: str
    value: float
    change: float | None  # vs previous run in the series
    run_alert: bool
    moving_average: float | None  # over the `window` runs ending here; None until enough runs


class DriftReport(BaseModel):
    metric: Metric
    window: int
    threshold: float
    max_drop: float
    dataset_version: str | None
    points: list[RunPoint]  # oldest first
    moving_average: float | None
    status: Status
    alerted_runs_in_window: list[str]
    message: str


def load_history(results_dir: Path, *, dataset_version: str | None = None,
                 up_to: datetime | None = None) -> list[tuple[Path, EvalRun]]:
    """Saved runs, oldest first, optionally limited to one dataset version and to runs up to a time."""
    runs = []
    for path in results_dir.glob("*.json"):
        try:
            run = EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, ValueError, OSError):
            continue
        if dataset_version is not None and run.dataset_version != dataset_version:
            continue
        if up_to is not None and run.started_at > up_to:
            continue
        runs.append((path, run))
    return sorted(runs, key=lambda pr: pr[1].started_at)


def detect_drift(
    history: list[tuple[Path, EvalRun]],
    *,
    metric: Metric = "pass_rate",
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
    max_drop: float = DEFAULT_MAX_DROP,
) -> DriftReport:
    if window < 2:
        raise ValueError("window must be at least 2")

    points: list[RunPoint] = []
    for path, run in history:
        value = metric_value(run, metric)
        if value is None:  # e.g. summary score on a --no-judge run
            continue
        prev = points[-1].value if points else None
        change = None if prev is None else round(value - prev, 4)
        values = [p.value for p in points[-(window - 1):]] + [value]
        points.append(RunPoint(
            file=path.name, started_at=run.started_at, prompt_version=run.prompt_version, model=run.model,
            value=value, change=change,
            # small epsilon so a drop of exactly max_drop (after rounding) doesn't alert
            run_alert=change is not None and change < -max_drop - 1e-9,
            moving_average=round(sum(values) / window, 4) if len(values) == window else None,
        ))

    dataset_version = history[-1][1].dataset_version if history else None
    label = metric.replace("_", " ")
    if len(points) < window:
        return DriftReport(
            metric=metric, window=window, threshold=threshold, max_drop=max_drop,
            dataset_version=dataset_version, points=points, moving_average=None,
            status="insufficient_data", alerted_runs_in_window=[],
            message=f"Not enough runs for a {window}-run moving average of {label}: have {len(points)}.",
        )

    in_window = points[-window:]
    ma = in_window[-1].moving_average
    alerted = [p.file for p in in_window if p.run_alert]
    if ma >= threshold:
        status, message = "ok", f"{window}-run moving average of {label} is {ma:.1%} (threshold {threshold:.0%})."
    elif alerted:
        status = "below_threshold_alerted"
        message = (f"{window}-run moving average of {label} is {ma:.1%}, below {threshold:.0%}; "
                   f"already flagged by per-run alerts on {len(alerted)} run(s) in the window.")
    else:
        status = "slow_drift"
        message = (f"SLOW DRIFT: {window}-run moving average of {label} is {ma:.1%}, below {threshold:.0%}, "
                   f"and no single run in the window dropped more than {max_drop * 100:.0f} points.")

    return DriftReport(
        metric=metric, window=window, threshold=threshold, max_drop=max_drop,
        dataset_version=dataset_version, points=points, moving_average=ma,
        status=status, alerted_runs_in_window=alerted, message=message,
    )
