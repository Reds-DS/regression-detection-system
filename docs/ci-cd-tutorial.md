# Tutorial: a CI gate for prompt changes on GitHub

This tutorial sets up a GitHub Actions workflow that runs on every pull request (PR) that changes a
file in `prompts/`. The workflow:

1. evaluates the **base branch** (the baseline) and the **PR** on the same machine,
2. builds the HTML report,
3. posts a summary comment on the PR with a pass/fail status,
4. fails the `prompt-eval` check when it finds **critical regressions**. With branch protection, a
   failed check blocks the merge.

```
PR changes prompts/ ─► detect changes ─► install Ollama + models ─► eval base branch ─┐
                                                                    eval PR ──────────┤
                                     PR comment ◄─ summary.md ◄─ gate (ci.py) ◄───────┘
                                     artifact   ◄─ report.html        │
                                     merge blocked ◄─ check fails ◄───┘ (critical regressions)
```

---

## 0. Before you start

You need:

- a GitHub account,
- `git` on your computer (`git --version`),
- optional: the GitHub CLI `gh` (`gh --version`), which makes some steps shorter.

> **Branch protection on private repositories.** On a free GitHub account, GitHub enforces branch
> protection only on **public** repositories. For a private repository you need GitHub Pro, Team or
> Enterprise. Without branch protection, the check still runs and still fails, but GitHub lets
> people merge anyway.

---

## 1. The files

These files make up the CI. They are already in the project:

| File | What it does |
|---|---|
| `.github/workflows/prompt-eval.yml` | The GitHub Actions workflow. |
| `email_classifier/ci.py` | The gate: compares two runs, writes the PR comment (`summary.md`) and the HTML report, and exits with code 1 on critical regressions. |
| `email_classifier/evaluate.py` | The eval runner. Its `--output` option saves a run to a chosen file, which CI uses. |
| `tests/test_ci.py` | Tests for the gate rules, the comment and the exit codes. |
| `pyproject.toml`, `uv.lock`, `.python-version` | The dependencies, their exact locked versions, and the Python version. CI installs them with `uv sync --locked`. |
| `.gitignore` | Keeps `.venv/`, caches and generated reports out of git. |

### How the gate decides (`email_classifier/ci.py`)

**Critical: the check fails and the merge is blocked** when one or more of these is true:

1. The pass rate dropped by **more than 5 points** compared with the baseline.
2. A case of difficulty **easy** passed in the baseline and fails in the PR.
3. The classifier returned **no valid output** for a case (a model error or invalid JSON).

**Warnings: shown in the comment but not blocking:**

- other regressions (on average or difficult cases),
- settings that differ between the two runs.

To change the rules, edit the workflow:

- `MAX_DROP: "0.05"` sets the pass-rate limit (0.05 = 5 points).
- Adding `--critical-difficulty average` to the gate step also blocks on regressions of average
  cases. You can repeat the option.

### Why the baseline is evaluated inside CI

The workflow evaluates the base branch on the same runner as the PR. It doesn't reuse your laptop
run. A different CPU can change a model's output, even at temperature 0, and that would show up as
fake regressions. Running both on the same machine compares only the prompt change.

---

## 2. Put the project on GitHub

Run these commands in the project folder (`regression-detection-system`).

**2.1 Create the local repository and the first commit:**

```powershell
git init -b main
git add .
git status          # check: no .venv/, no __pycache__/ in the list
git commit -m "Email classifier with eval pipeline and prompt CI gate"
```

**2.2 Create the GitHub repository and push.** Choose one of the two methods.

With the GitHub CLI:

```powershell
gh auth login
gh repo create regression-detection-system --public --source . --push
```

Or with the website:

1. Go to <https://github.com/new>.
2. Enter the name `regression-detection-system`. Do **not** add a README, `.gitignore` or license,
   because the project already has its files.
3. Click **Create repository**, then run:

```powershell
git remote add origin https://github.com/<your-user>/regression-detection-system.git
git push -u origin main
```

> The workflow must be on `main` **before** you open a PR. It evaluates the base branch with the
> code that is on that branch.

**2.3 Check the Actions settings.** Open the repository and go to **Settings → Actions → General**:

- **Actions permissions:** "Allow all actions and reusable workflows", or allow at least the
  `actions/*` actions.
- **Workflow permissions:** the default ("Read repository contents") is fine. The workflow asks for
  `pull-requests: write` itself, so it can post the comment.

---

## 3. Open a first PR that changes a prompt

Create a new prompt version on a new branch. Prompt files are versioned, so add a new file and
don't edit `v1.yaml`.

```powershell
git switch -c prompt-v2
copy prompts\v1.yaml prompts\v2.yaml
```

Edit `prompts/v2.yaml`:

- set `version: v2`,
- update `timestamp`,
- change `system_prompt`.

Then push and open the PR:

```powershell
git add prompts/v2.yaml
git commit -m "Add prompt v2"
git push -u origin prompt-v2
gh pr create --fill          # or open the PR on github.com
```

Open the **Actions** tab. The `prompt-eval` workflow starts and runs two jobs:

1. **detect prompt changes** (a few seconds),
2. **prompt-eval**: installs Ollama, downloads `llama3.1:8b` (4.9 GB), runs the unit tests, then
   evaluates the base branch and the PR.

**How long it takes.** GitHub's standard runners have no GPU, so the model runs on the CPU. I have
not measured a run on GitHub's hardware. Expect very roughly:

- **20–40 minutes** on a public repository (4 CPU cores),
- longer on a private repository (2 CPU cores).

The timeout is set to 150 minutes.

---

## 4. Make the check required: block the merge

Do this **after** the first run. GitHub only lists a check in the settings once it has run at least
once.

1. Go to **Settings → Rules → Rulesets → New ruleset → New branch ruleset**.
2. Fill in the ruleset:
   - **Ruleset name:** `protect main`
   - **Enforcement status:** Active
   - **Target branches:** Add target → Include default branch
3. Enable these rules:
   - **Require a pull request before merging**
   - **Require status checks to pass** → Add checks → type `prompt-eval` and select it
   - **Block force pushes**
4. Leave the **Bypass list** empty, so administrators can't merge a failing PR either.
5. Click **Create**.

You can also use the older page, **Settings → Branches → Add classic branch protection rule** for
`main`, with the same options.

**Why PRs that don't touch `prompts/` still merge.** The workflow starts on every PR, and the
`changes` job skips the eval when `prompts/` didn't change. GitHub counts a skipped required check
as passed.

The alternative would be a `paths: prompts/**` filter on the trigger. Then the workflow would not
start at all on other PRs, and the required check would stay "Expected — waiting" forever, which
blocks those PRs.

---

## 5. Read the results

**PR comment.** A comment titled "✅ Prompt eval passed" or "❌ Prompt eval failed" shows:

- the scorecard: pass rate, exact match, and pass rate for each category,
- the critical findings and the warnings,
- the table of regressed cases (baseline output vs PR output).

Each new push to the PR updates the same comment. It doesn't add a new one.

**HTML report.** Open the workflow run, then **Artifacts → prompt-eval-report**. The zip file
contains:

- `report.html`, the full report,
- `baseline.json` and `pr.json`, the raw results,
- `summary.md`, the comment text.

**Merge button.** If the check failed, GitHub shows "Merging is blocked". Fix the prompt, push
again, and the workflow runs again.

---

## 6. Test the gate on purpose

To see the block work, make a PR with a bad prompt. For example, create `prompts/v3.yaml` with this
system prompt:

```yaml
system_prompt: |
  Classify every email as general.
```

The billing, technical and account cases should fail. The gate blocks the PR on the pass-rate drop
and on regressions of easy cases.

---

## 7. Options

| Option | How |
|---|---|
| Change the blocking rules | `MAX_DROP` in the workflow; `--critical-difficulty` on the gate step. |
| Run on your own computer (faster, no download each time) | Use a **self-hosted runner**: **Settings → Actions → Runners → New self-hosted runner**, then set `runs-on: self-hosted` on the `prompt-eval` job. **Warning:** on a public repository, anyone can open a PR and run code on your computer. Use a self-hosted runner only for a private repository. |
| Use a different model | Change `CLASSIFIER_MODEL` (and `JUDGE_MODEL`). |

---

## 8. Troubleshooting

| Problem | Cause and fix |
|---|---|
| The `prompt-eval` check doesn't appear in the ruleset settings | The workflow hasn't run yet. Open a PR that changes `prompts/` first (step 3). |
| Every PR shows "Expected — waiting for status to be reported" | A `paths:` filter was added to the `on:` trigger. Remove it; the `changes` job does the filtering. |
| No comment on the PR | The PR comes from a fork. Fork PRs get a read-only token, so the comment step is skipped. The check and the artifact still work. |
| "Ollama did not start" | Open the step log. Check that `OLLAMA_VERSION` exists at <https://github.com/ollama/ollama/releases>. |
| The job is cancelled after 150 minutes | The runner is too slow, for example on a private repository (2 CPU cores). Raise `timeout-minutes` or use a self-hosted runner. |
| The eval of the base branch fails with "unrecognized arguments: --output" | `main` doesn't have the CI code yet. Merge the CI files into `main` first (step 2). |
| Unit tests fail in CI | Run `uv run pytest` on your computer, fix the problem, and push again. |
| "The lockfile at `uv.lock` needs to be updated" | You changed `pyproject.toml` but not the lock file. Run `uv lock`, commit `uv.lock`, and push again. |
