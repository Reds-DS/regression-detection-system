from datetime import datetime, timedelta, timezone

import pytest

from email_classifier.baseline import get_pinned_baseline, pin_baseline
from email_classifier.dataset import load_dataset
from email_classifier.drift import detect_drift, load_history
from email_classifier.evaluate import run_eval, save_run
from email_classifier.models import ClassificationResult
from email_classifier.report import build_report

DS = load_dataset("v1")
EMAIL = {s.id: s.email for s in DS.samples}
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def classifier(answers: dict[str, str], error: str = "model unavailable"):
    """Fake classifier: answers listed cases; raises RuntimeError(error) for the rest."""
    by_email = {EMAIL[i]: c for i, c in answers.items()}

    def classify(email, *, prompt_version, model):
        if email.body not in by_email:
            raise RuntimeError(error)
        return ClassificationResult(category=by_email[email.body], prompt_version=prompt_version, model=model)

    return classify


@pytest.fixture(scope="module")
def template_run():
    return run_eval("v1", "v1", classify=classifier({}), save=False, compare=False)


def save_series(tmp_path, template, rates, dataset_version="v1"):
    for i, rate in enumerate(rates):
        run = template.model_copy(update={
            "started_at": T0 + timedelta(days=i), "dataset_version": dataset_version,
            "overall": template.overall.model_copy(update={"pass_rate": rate}),
        })
        save_run(run, tmp_path)
    return load_history(tmp_path, dataset_version=dataset_version)


def test_slow_drift_fires_on_gradual_decline(tmp_path, template_run):
    # -2 pts per run: no per-run alert, but the 7-run average ends at 89%
    drift = detect_drift(save_series(tmp_path, template_run, [0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83]))
    assert drift.status == "slow_drift"
    assert drift.moving_average == pytest.approx(0.89)
    assert not any(p.run_alert for p in drift.points)
    assert "SLOW DRIFT" in drift.message


def test_no_slow_drift_when_a_run_already_alerted(tmp_path, template_run):
    drift = detect_drift(save_series(tmp_path, template_run, [0.95, 0.95, 0.87, 0.87, 0.86, 0.86, 0.86]))
    assert drift.moving_average == pytest.approx(0.8886, abs=1e-4)  # below 90%, but the -8 pt drop alerted
    assert drift.status == "below_threshold_alerted"
    assert len(drift.alerted_runs_in_window) == 1


def test_ok_and_insufficient_data(tmp_path, template_run):
    assert detect_drift(save_series(tmp_path / "a", template_run, [0.95] * 6)).status == "insufficient_data"
    assert detect_drift(save_series(tmp_path / "b", template_run, [0.95] * 7)).status == "ok"


def test_drop_of_exactly_max_drop_does_not_alert(tmp_path, template_run):
    drift = detect_drift(save_series(tmp_path, template_run, [0.90, 0.85]))
    assert drift.points[1].change == pytest.approx(-0.05) and not drift.points[1].run_alert
    drift = detect_drift(save_series(tmp_path / "x", template_run, [0.90, 0.849]))
    assert drift.points[1].run_alert


def test_moving_average_uses_only_the_window(tmp_path, template_run):
    drift = detect_drift(save_series(tmp_path, template_run, [0.10] + [0.95] * 7))
    assert drift.points[-1].moving_average == pytest.approx(0.95)
    assert drift.points[5].moving_average is None and drift.points[6].moving_average is not None


def test_history_filters_dataset_version(tmp_path, template_run):
    save_series(tmp_path, template_run, [0.9, 0.9], dataset_version="v1")
    save_series(tmp_path, template_run, [0.5], dataset_version="v2")
    assert len(load_history(tmp_path, dataset_version="v1")) == 2
    assert len(load_history(tmp_path)) == 3


def test_pin_baseline_roundtrip(tmp_path):
    path = tmp_path / "baseline.yaml"
    assert get_pinned_baseline(path) is None
    pin_baseline(tmp_path / "results" / "run-a.json", path)
    assert get_pinned_baseline(path).results_file == "run-a.json"


def test_report_shows_regressions_side_by_side(tmp_path):
    base_answers = {"email-001": "billing", "email-009": "billing", "email-004": "account"}
    run_eval("v1", "v1", classify=classifier(base_answers), results_dir=tmp_path)
    # email-001 now errors, with an HTML payload in the error text: the report must escape it
    new_answers = {"email-009": "general", "email-004": "technical"}
    run_eval("v1", "v1", classify=classifier(new_answers, error="<script>alert(1)</script> bad"),
             results_dir=tmp_path)
    (base_path, _), (run_path, _) = load_history(tmp_path)

    page = build_report(run_path, base_path, baseline_source="test", results_dir=tmp_path)

    regressions = page.split("Regressions: passed in baseline")[1].split("Improvements:")[0]
    assert "email-009" in regressions and "email-001" in regressions and "email-004" not in regressions
    assert '<span class="category">billing</span>' in regressions      # baseline output
    assert '<span class="category">general</span>' in regressions      # this run's output
    improvements = page.split("Improvements: failed in baseline")[1].split("Trends")[0]
    assert "email-004" in improvements
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert 'id="trend-scores"' in page and 'id="trend-drift"' in page
    assert "Not enough runs" in page  # 2 runs < 7-run window
    assert "prompt v1" in page and "llama3.1:8b" in page


def test_report_flags_same_run_baseline(tmp_path):
    run_eval("v1", "v1", classify=classifier({"email-001": "billing"}), results_dir=tmp_path)
    (path, _), = load_history(tmp_path)
    page = build_report(path, path, baseline_source="test", results_dir=tmp_path)
    assert "the baseline is this same run" in page
