"""Run the classifier against a versioned eval dataset, score it, and compare with the previous run.

CLI:
    python -m email_classifier.evaluate                      # latest prompt + latest dataset
    python -m email_classifier.evaluate --prompt-version v1 --dataset-version v1
    python -m email_classifier.evaluate --concurrency 4
    python -m email_classifier.evaluate --baseline evals/results/<file>.json

Per test case it stores: predicted category, exact match, pass (expected or alternative),
latency and token usage.

Each run is saved to evals/results/prompt-<v>__dataset-<v>__<model>__<UTC time>.json and compared
with the previous saved run: pass-rate delta, per-category deltas, and the cases that
flipped fail -> pass (improvements) or pass -> fail (regressions).

--concurrency N sends N requests at a time. It only speeds things up if the Ollama server
accepts that many at once (OLLAMA_NUM_PARALLEL >= N); otherwise requests queue. Batched
requests can change model outputs slightly, so compare runs made with the same concurrency.
"""

from __future__ import annotations

import argparse
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .classifier import MODEL, classify_email
from .dataset import EvalSample, load_dataset
from .diff import diff_runs, find_previous_run, load_run
from .drift import detect_drift, load_history
from .models import Category, EmailInput
from .prompts import load_prompt
from .run_models import EvalRun, RunDiff, RunMetrics, SampleResult, Score

RESULTS_DIR = Path(__file__).resolve().parent.parent / "evals" / "results"

Progress = Callable[[SampleResult], None]  # called once per case, when it is classified


# --- per-case work --------------------------------------------------------------

def _classify_case(sample: EvalSample, classify: Callable, prompt_version: str, model: str) -> SampleResult:
    result = SampleResult(id=sample.id, difficulty=sample.difficulty.value, choice=sample.choice,
                          expected=sample.output, alternative=sample.alternative_output)
    start = time.perf_counter()
    try:
        out = classify(EmailInput(body=sample.email), prompt_version=prompt_version, model=model)
    except Exception as exc:  # one bad case is recorded as a failure, not a crashed run
        result.error = f"{type(exc).__name__}: {exc}"
    else:
        result.predicted = out.category
        result.exact_match = out.category == sample.output
        result.passed = sample.accepts(out.category)
        result.server_latency_s = out.usage.server_duration_s
        result.input_tokens = out.usage.input_tokens
        result.output_tokens = out.usage.output_tokens
    result.latency_s = round(time.perf_counter() - start, 2)
    return result


def _pool_map(fn: Callable[..., SampleResult], jobs: Iterable[tuple], concurrency: int,
              on_done: Progress | None) -> list[SampleResult]:
    """Run fn(*job) for each job with up to `concurrency` in flight; returns results in completion order."""
    done = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in as_completed([pool.submit(fn, *job) for job in jobs]):
            result = future.result()
            done.append(result)
            if on_done:
                on_done(result)
    return done


# --- aggregation ----------------------------------------------------------------

def _rate(n: int, total: int) -> float | None:
    return round(n / total, 4) if total else None


def _score(results: list[SampleResult]) -> Score:
    total = len(results)
    passed = sum(r.passed for r in results)
    exact = sum(r.exact_match for r in results)
    return Score(total=total, passed=passed, pass_rate=_rate(passed, total),
                 exact_matches=exact, exact_match_rate=_rate(exact, total))


def _grouped(results: list[SampleResult], key: str) -> dict[str, Score]:
    groups: dict[str, list[SampleResult]] = defaultdict(list)
    for r in results:
        groups[getattr(r, key)].append(r)
    return {name: _score(group) for name, group in groups.items()}


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def _metrics(results: list[SampleResult]) -> RunMetrics:
    latencies = [r.latency_s for r in results if r.latency_s is not None and r.error is None]
    return RunMetrics(
        latency_mean_s=round(sum(latencies) / len(latencies), 2) if latencies else None,
        latency_p50_s=_percentile(latencies, 0.5),
        latency_p95_s=_percentile(latencies, 0.95),
        input_tokens_total=sum(r.input_tokens or 0 for r in results),
        output_tokens_total=sum(r.output_tokens or 0 for r in results),
    )


# --- run ------------------------------------------------------------------------

def run_eval(
    prompt_version: str | None = None,
    dataset_version: str | None = None,
    *,
    model: str = MODEL,
    concurrency: int = 1,
    classify: Callable = classify_email,
    compare: bool = True,
    baseline: Path | None = None,
    save: bool = True,
    results_dir: Path = RESULTS_DIR,
    on_progress: Progress | None = None,
) -> EvalRun:
    """Classify every case, compute metrics, compare with a baseline, and save the run.

    baseline=None compares with the most recent saved run in results_dir; compare=False skips
    the comparison.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    prompt = load_prompt(prompt_version)
    dataset = load_dataset(dataset_version)
    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()

    classified = _pool_map(_classify_case, [(s, classify, prompt.version, model) for s in dataset.samples],
                           concurrency, on_progress)
    by_id = {r.id: r for r in classified}

    results = [by_id[s.id] for s in dataset.samples]  # dataset order, for line-by-line comparison
    run = EvalRun(
        prompt_version=prompt.version,
        dataset_version=dataset.version,
        model=model,
        concurrency=concurrency,
        started_at=started_at,
        duration_s=round(time.perf_counter() - start, 1),
        overall=_score(results),
        metrics=_metrics(results),
        by_category={c.value: _score([r for r in results if r.expected == c]) for c in Category},
        by_difficulty=_grouped(results, "difficulty"),
        by_choice=_grouped(results, "choice"),
        comparison=None,
        results=results,
    )

    if compare:
        found = (baseline, load_run(baseline)) if baseline else find_previous_run(results_dir, started_at)
        if found:
            run.comparison = diff_runs(found[1], run, baseline_file=found[0].name)
    if save:
        save_run(run, results_dir)
    return run


def save_run(run: EvalRun, results_dir: Path = RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    model = re.sub(r"[^A-Za-z0-9.-]+", "-", run.model)
    stamp = run.started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    stem = f"prompt-{run.prompt_version}__dataset-{run.dataset_version}__{model}__{stamp}"
    path = results_dir / f"{stem}.json"
    n = 1
    while path.exists():  # never overwrite an earlier run: it may be someone's baseline
        n += 1
        path = results_dir / f"{stem}_{n}.json"
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return path


# --- CLI ------------------------------------------------------------------------

def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _pts(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f} pts"


def _print_progress(r: SampleResult) -> None:
    status = "PASS" if r.passed else ("ERROR" if r.error else "FAIL")
    got = r.predicted.value if r.predicted else r.error
    tokens = f"{r.input_tokens}->{r.output_tokens} tok" if r.input_tokens is not None else ""
    print(f"{status:5} {r.id} [{r.difficulty}] expected={r.expected.value} got={got} ({r.latency_s}s {tokens})",
          flush=True)


def _print_table(title: str, scores: dict[str, Score]) -> None:
    print(title)
    for name, s in scores.items():
        print(f"  {name[:70]:<70} pass {s.passed:>2}/{s.total:<2} {_pct(s.pass_rate):>6}   "
              f"exact {s.exact_matches:>2}/{s.total:<2} {_pct(s.exact_match_rate):>6}")


def _print_comparison(d: RunDiff, run: EvalRun) -> None:
    print(f"\nCompared with {d.baseline_file} (prompt {d.baseline_prompt_version}, dataset {d.baseline_dataset_version})")
    for w in d.warnings:
        print(f"  WARNING: {w}")
    print(f"  pass rate:     {_pts(d.pass_rate_delta)}  (now {_pct(run.overall.pass_rate)})")
    print(f"  exact match:   {_pts(d.exact_match_rate_delta)}  (now {_pct(run.overall.exact_match_rate)})")
    print("  per category (pass rate):")
    for cat, c in d.by_category.items():
        print(f"    {cat:<10} {_pct(c.pass_rate_before):>6} -> {_pct(c.pass_rate_after):>6}  {_pts(c.pass_rate_delta)}")
    for label, flips in (("Improvements (fail -> pass)", d.improvements), ("Regressions (pass -> fail)", d.regressions)):
        print(f"  {label}: {len(flips)}")
        for f in flips:
            before = f.before.value if f.before else "error"
            after = f.after.value if f.after else "error"
            print(f"    {f.id} expected={f.expected.value}: {before} -> {after}  [{f.choice[:50]}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the email classifier against an eval dataset.")
    parser.add_argument("--prompt-version", help="defaults to the latest in /prompts")
    parser.add_argument("--dataset-version", help="defaults to the latest in /evals/datasets")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="requests sent at once; needs OLLAMA_NUM_PARALLEL >= this value (default 1)")
    parser.add_argument("--baseline", type=Path, help="results file to compare with (default: previous run)")
    parser.add_argument("--no-save", action="store_true", help="don't write a results file")
    parser.add_argument("--output", type=Path,
                        help="write the results file to this path instead of evals/results (used by CI)")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")

    run = run_eval(
        args.prompt_version, args.dataset_version, model=args.model, concurrency=args.concurrency,
        baseline=args.baseline, save=False, on_progress=_print_progress,
    )

    m = run.metrics
    print(f"\nprompt {run.prompt_version} | dataset {run.dataset_version} | {run.model} "
          f"| concurrency {run.concurrency} | {run.duration_s}s")
    print(f"  pass rate {_pct(run.overall.pass_rate)} ({run.overall.passed}/{run.overall.total})   "
          f"exact match {_pct(run.overall.exact_match_rate)} ({run.overall.exact_matches}/{run.overall.total})")
    print(f"  latency mean {m.latency_mean_s}s  p50 {m.latency_p50_s}s  p95 {m.latency_p95_s}s")
    print(f"  tokens {m.input_tokens_total} in / {m.output_tokens_total} out")
    _print_table("By category (expected):", run.by_category)
    _print_table("By difficulty:", run.by_difficulty)
    _print_table("By choice:", run.by_choice)

    if run.comparison:
        _print_comparison(run.comparison, run)
    else:
        print("\nNo previous run to compare with.")

    if args.no_save:
        saved = None
    elif args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        saved = args.output
    else:
        saved = save_run(run)
    if saved:
        print(f"\nSaved {saved}")
    _print_drift(run, saved)


def _print_drift(run: EvalRun, saved: Path | None) -> None:
    """Rolling-average drift check over saved runs on the same dataset (plus this run if not in that folder)."""
    history = load_history(RESULTS_DIR, dataset_version=run.dataset_version, up_to=run.started_at)
    if saved is None or saved.resolve().parent != RESULTS_DIR.resolve():
        history.append((saved or Path("(this run, not saved)"), run))
    drift = detect_drift(history)
    point = drift.points[-1] if drift.points else None
    if point and point.run_alert:
        print(f"\nALERT: pass rate dropped {abs(point.change) * 100:.1f} points vs the previous run "
              f"(per-run alert above {drift.max_drop * 100:.0f} points).")
    prefix = "WARNING: " if drift.status == "slow_drift" else ""
    print(f"\nDrift: {prefix}{drift.message}")


if __name__ == "__main__":
    main()
