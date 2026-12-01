# Regression detection for LLM features

**Ship prompt and model changes with the same safety net as code changes.**

This project is a working template for a regression gate on an AI feature. A pull request
that changes a prompt is evaluated automatically against what is on `main`. The PR gets a
pass/fail comment, and the merge is **blocked** when quality drops.

The feature under test is a small email classifier. It is only there to illustrate the
approach. The gate, the evals, the diffing, the drift detection and the reports work the
same way for any LLM feature with a measurable output.

---

## The problem

Many teams ship AI improvements without the safeguards they use for ordinary code:

- **Prompts are edited in place.** A "small wording fix" goes straight to production, and
  nobody can say which version produced which answer.
- **"It looks better" replaces measurement.** Someone checks a handful of examples by hand.
  The cases that got worse are not in that handful.
- **Averages hide regressions.** The overall score goes up 2 points while five cases that
  used to work now fail, and some of them are the simple cases customers hit every day.
- **LLM behaviour drifts slowly.** No single change looks bad, but quality slides a point at
  a time over weeks. Checks that compare a run only with the previous run don't see it.
- **Nothing blocks the merge.** Even when an eval exists, it runs on someone's laptop, if
  at all, and its result is not connected to the merge button.

The result is bugs and unwanted behaviour in production, found by users instead of by the
pipeline.

## What this project does

It treats a prompt change like a code change and runs it through a quality gate before it
can reach `main`:

| Practice | How it is done here |
|---|---|
| **Versioned prompts** | Every prompt is a file `prompts/v<N>.yaml` with a version ID and timestamp. A change is a new file, never an in-place edit. |
| **Versioned eval dataset** | `evals/datasets/v<N>.yaml`: labelled emails, each with a difficulty level, the reason it is in the set (`choice`), and an optional second acceptable answer. Results always record which dataset they used. |
| **Evals with clear metrics** | Pass rate, exact match, per-category and per-difficulty pass rates, latency (mean, p50, p95), and token usage, stored **per test case**. |
| **Diffing against the baseline** | Every run is compared case by case with the baseline: the pass-rate change, the change per category, and the list of cases that flipped from pass to fail (**regressions**) or fail to pass (**improvements**). |
| **CI/CD gate on pull requests** | A GitHub Actions workflow evaluates `main` and the PR **on the same runner**, posts the result as a PR comment, and fails the check on critical regressions. |
| **Branch protection** | A ruleset makes the `prompt-eval` check required, so a failing PR **cannot be merged**, by administrators included. |
| **Drift detection** | A 7-run moving average catches slow degradation that no single run flags (details below). |
| **HTML report** | An HTML report shows the run's settings, a scorecard against the baseline, the regressed cases side by side, and trend charts over the last 10 runs. Every run is kept as a JSON file, so the history is never lost. |

### The core idea: diffing against `main`

A regression detector answers one question: **is the new version worse than what is already
in production?**

So the reference is not a fixed target score. The reference is the **baseline on the `main`
branch**. For every PR, the workflow:

1. checks out `main` next to the PR (`git worktree`),
2. runs the eval on `main` → the baseline,
3. runs the eval on the PR → the candidate,
4. compares them case by case.

Both runs happen on the same machine, in the same job. That matters: different hardware can
change a model's output, even at temperature 0, and would show up as fake regressions. Only
the prompt change is measured.

```mermaid
flowchart LR
    PR["Pull request<br/>changes prompts/"] --> D{"prompts/<br/>changed?"}
    D -- no --> S["check skipped<br/>(counts as passed)"]
    D -- yes --> B["eval main<br/>(baseline)"]
    D -- yes --> C["eval PR<br/>(candidate)"]
    B --> G["diff + gate"]
    C --> G
    G --> CM["PR comment<br/>✅ / ❌"]
    G --> R["HTML report<br/>(artifact)"]
    G -- critical regression --> X["check fails →<br/>merge blocked"]
```

### What blocks a merge

The gate is in [`email_classifier/ci.py`](email_classifier/ci.py).

**Critical** (the check fails and the merge is blocked):

1. The pass rate dropped by **more than 5 points** compared with the baseline.
2. A case of difficulty **easy** passed on `main` and fails in the PR. A gain on hard cases
   does not buy the right to break the simple ones.
3. The classifier returned **no valid output** for a case (model error or invalid JSON).

**Warnings** (shown in the comment, not blocking): other regressions, and runs that are not
fully comparable (a different dataset, model or concurrency).

Both thresholds are settings: `MAX_DROP` in the workflow, and `--critical-difficulty`
(repeatable) on the gate step.

### Example: the PR comment

This is the real comment the gate wrote for prompt v3 against prompt v2:

> ## ✅ Prompt eval passed
>
> **This PR:** prompt `v3` · dataset `v2` · `llama3.1:8b`
> **Baseline:** prompt `v2` · dataset `v2` · `llama3.1:8b` (base branch)
>
> | Metric | Baseline | This PR | Change |
> |---|---:|---:|---:|
> | Pass rate | 93.8% | 95.4% | +1.5 pts |
> | Exact match | 90.8% | 90.8% | no change |
> | Pass rate · billing | 94.4% | 94.4% | no change |
> | Pass rate · technical | 85.7% | 85.7% | no change |
> | Pass rate · account | 100.0% | 100.0% | no change |
> | Pass rate · general | 94.4% | 100.0% | +5.6 pts |
>
> **Warnings (not blocking)**
> - 1 regression(s) on other cases: email-023.
>
> **Regressions: passed in baseline, fail now (1)**
>
> | Case | Difficulty | Expected | Baseline | This PR |
> |---|---|---|---|---|
> | `email-023` | difficult | billing | billing | account |

The overall score went up, and the comment still shows the one case that got worse. That
case is a difficult one, so it is a warning, not a block. The gate itself was tested with a
deliberately bad prompt ("Classify every email as general."): the check failed and GitHub
blocked the merge.

### Drift: catching slow degradation

A per-run alert fires when the pass rate drops by more than 5 points from the previous run.
That catches sudden breaks, but not a slide of 1–2 points per run.

The drift check looks at the **moving average of the last 7 runs** on the same dataset:

| Status | Meaning |
|---|---|
| `ok` | The 7-run average is at or above the threshold (default 90%). |
| `slow_drift` | ⚠️ The average is below the threshold, **and no run in the window triggered a per-run alert**. Quality degraded gradually, and nothing else caught it. |
| `below_threshold_alerted` | The average is below the threshold, but a per-run alert already flagged the drop. |
| `insufficient_data` | Fewer than 7 runs on this dataset version. |

Only runs on the same dataset version are compared, because scores on different datasets
are not on the same scale.

### HTML report

`python -m email_classifier.report` builds an HTML report:

- **Run metadata:** prompt version, dataset version, model, timestamp, concurrency, duration.
- **Scorecard against the baseline:** pass rate, exact match, pass rate per category,
  latency (mean and p95), and input and output tokens. Each row shows the change, marked as
  better or worse.
- **Regressed cases side by side:** the email, the expected label, the baseline output and
  the new output.
- **Trend charts** over the last 10 runs, plus the drift chart with the moving average and
  the threshold.

Before the report is built, you confirm which run is the baseline. You can pin it in
`evals/baseline.yaml` so it doesn't need confirming again. Every run is saved as JSON in
`evals/results/`, so the history is complete.

**Cost:** the model runs locally on [Ollama](https://ollama.com), so there is no per-token
bill. Token counts and latency are tracked anyway, as the cost metrics. They show, for
example, that the few-shot prompt v3 uses 2.3× the input tokens of v2 (34,793 vs 15,228 for
the 65 emails) for +1.5 points of pass rate. With a hosted model, the same token counts
convert directly into money.

---

## The example feature: an email classifier

A customer email goes in. One label comes out: `billing`, `technical`, `account` or
`general`.

- **Model:** `llama3.1:8b` on Ollama, temperature 0, with structured JSON output.
- **Validation:** Pydantic models for the input email, the model output, prompt files,
  dataset files and saved runs. An invalid output is recorded as an error, not silently
  accepted.
- **Dataset v2:** 65 emails (11 easy, 8 average, 46 difficult). It covers implicit topics,
  several topics in one email, edge cases, noisy and mixed-language text, and long emails.
  7 ambiguous emails accept a second answer.

**Results so far** (dataset v2, same machine and settings):

| Prompt | What changed | Pass rate | Exact match |
|---|---|---:|---:|
| v1 | Category names only | 83.1% | 76.9% |
| v2 | A short definition for each category, and a rule for emails with several topics | 93.8% | 90.8% |
| v3 | v2 plus one example per category (examples written for the prompt, not taken from the eval set) | 95.4% | 90.8% |

---

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) (or Docker,
see below).

```bash
ollama pull llama3.1:8b
uv sync                      # Python 3.12 environment from uv.lock
uv run pytest                # unit tests (no model needed)
```

Classify one email:

```bash
uv run python -m email_classifier --subject "Refund" --body "I was charged twice this month."
```

Run the eval and build the report:

```bash
# Newest prompt on the newest dataset. 4 requests at a time (needs OLLAMA_NUM_PARALLEL >= 4).
uv run python -m email_classifier.evaluate --concurrency 4

# A specific prompt and dataset
uv run python -m email_classifier.evaluate --prompt-version v2 --dataset-version v2

# HTML report for the latest run; asks you to confirm the baseline
uv run python -m email_classifier.report --open
```

With Docker instead of a local Python setup, see [docs/docker.md](docs/docker.md).

### Set up the CI gate on your fork

The step-by-step guide is in [docs/ci-cd-tutorial.md](docs/ci-cd-tutorial.md). In short:

1. Push the repository to GitHub, then open a PR that adds a prompt version.
2. After the first run, add a ruleset on `main` with **Require status checks to pass**:
   `prompt-eval`.
3. Every later PR that touches `prompts/` is evaluated and gated. PRs that don't touch
   `prompts/` skip the eval, and the skipped check counts as passed.

On a free GitHub plan, branch protection is enforced on public repositories only.

---

## Project structure

```
prompts/                    versioned system prompts (v1, v2, v3, ...)
evals/
  datasets/                 versioned eval datasets
  results/                  one JSON file per eval run (the history)
  baseline.yaml             the pinned baseline run for local reports
  reports/                  generated HTML reports (not committed)
email_classifier/
  classifier.py             the feature: email → label (Ollama, structured output)
  models.py                 Pydantic models: input, output, prompt files
  dataset.py                dataset loading and validation
  evaluate.py               eval runner: per-case metrics, concurrency, saving runs
  diff.py                   run-to-run comparison: deltas, regressions, improvements
  drift.py                  per-run alerts and 7-run moving-average drift detection
  report.py                 HTML report: scorecard, regressed cases, trend charts
  ci.py                     the CI gate: PR comment, report, exit code
.github/workflows/
  prompt-eval.yml           the GitHub Actions workflow
tests/                      unit tests (fake model client, no Ollama needed)
docs/                       CI/CD tutorial and Docker guide
```

---

## Future improvements

- **Slack alert on regressions.** Post to a channel when the gate finds a critical
  regression or the drift check reports `slow_drift`, for example: *"PR #12 (prompt v4):
  3 regressions, pass rate dropped from 90% to 80%. Merge blocked. [report]"*. The data is
  already in `GateResult` and `DriftReport`; it needs a webhook step in the workflow.
- **A monitoring dashboard,** for example in Metabase. Load `evals/results/*.json` to follow
  quality, latency and token cost across all runs and branches.
