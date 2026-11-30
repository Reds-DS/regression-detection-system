"""Pydantic models for saved eval runs and run-to-run comparisons."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from .models import Category


class SampleResult(BaseModel):
    """Everything measured for one test case."""

    id: str
    difficulty: str
    choice: str
    expected: Category
    alternative: Category | None

    # Classification
    predicted: Category | None = None
    exact_match: bool = False  # predicted == expected
    passed: bool = False  # predicted == expected or alternative
    summary: str | None = None
    latency_s: float | None = None  # wall clock, includes queueing when concurrency > 1
    server_latency_s: float | None = None  # Ollama total_duration for this request
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None

    # LLM judge (summary quality)
    summary_score: int | None = None
    summary_reasoning: str | None = None
    judge_latency_s: float | None = None
    judge_input_tokens: int | None = None
    judge_output_tokens: int | None = None
    judge_error: str | None = None


class Score(BaseModel):
    total: int
    passed: int
    pass_rate: float | None  # None when total == 0
    exact_matches: int
    exact_match_rate: float | None


class RunMetrics(BaseModel):
    summary_score_mean: float | None
    summaries_scored: int
    latency_mean_s: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    input_tokens_total: int
    output_tokens_total: int
    judge_input_tokens_total: int
    judge_output_tokens_total: int


class CategoryDelta(BaseModel):
    pass_rate_before: float | None
    pass_rate_after: float | None
    pass_rate_delta: float | None
    exact_match_rate_before: float | None
    exact_match_rate_after: float | None
    exact_match_rate_delta: float | None


class Flip(BaseModel):
    id: str
    choice: str
    expected: Category
    alternative: Category | None
    before: Category | None  # predicted category in the baseline run
    after: Category | None  # predicted category in this run


class RunDiff(BaseModel):
    baseline_file: str
    baseline_started_at: datetime
    baseline_prompt_version: str
    baseline_dataset_version: str
    pass_rate_delta: float | None
    exact_match_rate_delta: float | None
    summary_score_delta: float | None
    by_category: dict[str, CategoryDelta]
    improvements: list[Flip]  # fail -> pass
    regressions: list[Flip]  # pass -> fail
    warnings: list[str]


class EvalRun(BaseModel):
    prompt_version: str
    dataset_version: str
    model: str
    concurrency: int
    judge_model: str | None
    judge_prompt_version: str | None
    started_at: datetime
    duration_s: float
    overall: Score
    metrics: RunMetrics
    by_category: dict[str, Score]
    by_difficulty: dict[str, Score]
    by_choice: dict[str, Score]
    comparison: RunDiff | None
    results: list[SampleResult]
