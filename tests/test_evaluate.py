import json
import random
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from email_classifier.dataset import load_dataset
from email_classifier.diff import find_previous_run
from email_classifier.evaluate import run_eval, save_run
from email_classifier.judge import JudgeError, JudgeResult, judge_summary
from email_classifier.models import ClassificationResult, Usage

DS = load_dataset("v1")
EMAIL = {s.id: s.email for s in DS.samples}


def make_classifier(answers: dict[str, str]):
    """Fake classifier: answers by case ID (looked up via email text), raises for anything else."""
    by_email = {EMAIL[case_id]: cat for case_id, cat in answers.items()}

    def classify(email, *, prompt_version, model):
        if email.body not in by_email:
            raise RuntimeError("model unavailable")
        return ClassificationResult(category=by_email[email.body], summary="A summary.",
                                    prompt_version=prompt_version, model=model,
                                    usage=Usage(input_tokens=100, output_tokens=20, server_duration_s=0.5))

    return classify


def fake_judge(score=4, fail_on=None):
    def judge(email, summary, *, model, prompt_version):
        if fail_on and email == EMAIL[fail_on]:
            raise JudgeError("bad judge output")
        return JudgeResult(reasoning="Fine.", score=score, judge_model=model, judge_prompt_version=prompt_version,
                           usage=Usage(input_tokens=300, output_tokens=40))

    return judge


def test_run_collects_per_case_metrics(tmp_path):
    answers = {"email-001": "billing",     # exact match
               "email-002": "technical",   # wrong
               "email-026": "account"}     # alternative output: passes, not exact
    run = run_eval("v1", "v1", classify=make_classifier(answers), judge=fake_judge(fail_on="email-002"),
                   results_dir=tmp_path)
    r = {x.id: x for x in run.results}

    assert r["email-001"].exact_match and r["email-001"].passed
    assert not r["email-002"].exact_match and not r["email-002"].passed
    assert r["email-026"].passed and not r["email-026"].exact_match
    assert r["email-003"].error == "RuntimeError: model unavailable"

    # judge: scored only where a summary exists; judge errors recorded per case
    assert r["email-001"].summary_score == 4 and r["email-001"].summary_reasoning == "Fine."
    assert r["email-002"].summary_score is None and "bad judge output" in r["email-002"].judge_error
    assert r["email-003"].summary_score is None and r["email-003"].judge_error is None

    # latency + tokens per case
    assert r["email-001"].latency_s is not None and r["email-001"].server_latency_s == 0.5
    assert (r["email-001"].input_tokens, r["email-001"].output_tokens) == (100, 20)
    assert (r["email-001"].judge_input_tokens, r["email-001"].judge_output_tokens) == (300, 40)

    assert run.overall.passed == 2 and run.overall.exact_matches == 1
    assert run.metrics.summary_score_mean == 4 and run.metrics.summaries_scored == 2
    assert run.metrics.input_tokens_total == 300 and run.metrics.judge_input_tokens_total == 600
    assert set(run.by_category) == {"billing", "technical", "account", "general"}
    assert run.comparison is None  # first run: nothing to compare with

    saved = list(tmp_path.glob("prompt-v1__dataset-v1__*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text(encoding="utf-8"))["results"][0]["summary_score"] == 4


def test_no_judge(tmp_path):
    run = run_eval("v1", "v1", classify=make_classifier({"email-001": "billing"}), judge=None, save=False)
    assert run.judge_model is None and run.metrics.summary_score_mean is None
    assert all(x.summary_score is None for x in run.results)


def test_compares_with_previous_run(tmp_path):
    base_answers = {"email-001": "billing", "email-004": "account", "email-009": "billing", "email-026": "billing"}
    run_eval("v1", "v1", classify=make_classifier(base_answers), judge=fake_judge(3), results_dir=tmp_path)
    time.sleep(0.01)

    new_answers = {**base_answers,
                   "email-004": "technical",   # fail -> pass (improvement)
                   "email-009": "general",     # pass -> fail (regression)
                   "email-026": "account"}     # pass -> pass via alternative: not a flip
    run = run_eval("v1", "v1", classify=make_classifier(new_answers), judge=fake_judge(5), results_dir=tmp_path)
    d = run.comparison

    assert d is not None and d.warnings == []
    assert [f.id for f in d.improvements] == ["email-004"]
    assert (d.improvements[0].before.value, d.improvements[0].after.value) == ("account", "technical")
    assert [f.id for f in d.regressions] == ["email-009"]
    assert d.pass_rate_delta == 0  # one up, one down
    assert d.summary_score_delta == 2
    assert d.by_category["technical"].pass_rate_delta == pytest.approx(1 / 9, abs=1e-3)
    assert d.by_category["billing"].pass_rate_delta == pytest.approx(-1 / 13, abs=1e-3)
    assert d.by_category["billing"].exact_match_rate_delta == pytest.approx(-2 / 13, abs=1e-3)
    assert d.by_category["general"].pass_rate_delta == 0

    # the comparison is stored in the saved run
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_comparison_warns_on_setting_changes(tmp_path):
    run_eval("v1", "v1", classify=make_classifier({}), judge=None, results_dir=tmp_path)
    time.sleep(0.01)
    run = run_eval("v1", "v1", classify=make_classifier({}), judge=None, concurrency=2, results_dir=tmp_path)
    assert run.comparison.warnings == ["concurrency differs: 1 -> 2"]


def test_find_previous_run_picks_latest_before(tmp_path):
    run = run_eval("v1", "v1", classify=make_classifier({}), judge=None, save=False)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for days in (0, 2, 1):
        save_run(run.model_copy(update={"started_at": t0 + timedelta(days=days)}), tmp_path)
    (tmp_path / "garbage.json").write_text("{not json", encoding="utf-8")

    path, prev = find_previous_run(tmp_path, before=t0 + timedelta(days=1, hours=12))
    assert prev.started_at == t0 + timedelta(days=1)
    assert find_previous_run(tmp_path, before=t0) is None


def test_judge_summary_parses_and_validates():
    class FakeOllama:
        def __init__(self, content):
            self.content, self.calls = content, []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(message=SimpleNamespace(content=self.content),
                                   prompt_eval_count=250, eval_count=30, total_duration=2_000_000_000)

    client = FakeOllama('{"reasoning": "Accurate.", "score": 5}')
    result = judge_summary("I was charged twice.", "The customer was charged twice.", client=client)
    assert result.score == 5 and result.judge_prompt_version == "v1"
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.server_duration_s) == (250, 30, 2.0)
    assert "<summary>\nThe customer was charged twice.\n</summary>" in client.calls[0]["messages"][1]["content"]

    with pytest.raises(JudgeError):
        judge_summary("x", "y", client=FakeOllama('{"reasoning": "?", "score": 7}'))


def test_concurrency_overlaps_requests_and_keeps_order():
    lock = threading.Lock()
    active = peak = 0

    def slow_classify(email, *, prompt_version, model):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(random.uniform(0.01, 0.05))  # finish out of order
        with lock:
            active -= 1
        return ClassificationResult(category="general", summary="A summary.",
                                    prompt_version=prompt_version, model=model)

    finished = []
    run = run_eval("v1", "v1", classify=slow_classify, judge=fake_judge(), concurrency=4, save=False,
                   compare=False, on_progress=lambda stage, r: finished.append((stage, r.id)))

    assert peak == 4
    assert run.concurrency == 4
    assert [r.id for r in run.results] == [s.id for s in DS.samples]
    assert sorted(i for stage, i in finished if stage == "classified") == sorted(EMAIL)
    assert sorted(i for stage, i in finished if stage == "judged") == sorted(EMAIL)

    with pytest.raises(ValueError):
        run_eval("v1", "v1", classify=slow_classify, concurrency=0, save=False)
