import subprocess
import sys

from email_classifier.ci import COMMENT_MARKER, build_summary, evaluate_gate
from email_classifier.dataset import load_dataset
from email_classifier.diff import diff_runs
from email_classifier.evaluate import run_eval
from email_classifier.models import ClassificationResult

DS = load_dataset("v1")
EMAIL = {s.id: s.email for s in DS.samples}
EXPECTED = {s.id: s.output.value for s in DS.samples}


def classifier(answers: dict[str, str]):
    """Fake classifier: answers listed cases, raises (= error) for the rest unless answers has '*'."""
    def classify(email, *, prompt_version, model):
        case = next(i for i, e in EMAIL.items() if e == email.body)
        if case not in answers:
            raise RuntimeError("model unavailable")
        return ClassificationResult(category=answers[case], summary="A summary.",
                                    prompt_version=prompt_version, model=model)
    return classify


def run_with(answers):
    return run_eval("v1", "v1", classify=classifier(answers), judge=None, save=False, compare=False)


ALL_CORRECT = dict(EXPECTED)


def gate_for(base_answers, pr_answers, **kw):
    base, pr = run_with(base_answers), run_with(pr_answers)
    diff = diff_runs(base, pr, baseline_file="base.json")
    return base, pr, diff, evaluate_gate(base, pr, diff, **kw)


def test_identical_runs_pass():
    *_, gate = gate_for(ALL_CORRECT, ALL_CORRECT)
    assert gate.passed and gate.critical == [] and gate.warnings == []


def test_regression_on_easy_case_blocks():
    *_, gate = gate_for(ALL_CORRECT, {**ALL_CORRECT, "email-001": "general"})  # email-001 is easy
    assert not gate.passed
    assert any("easy" in c and "email-001" in c for c in gate.critical)


def test_one_difficult_regression_only_warns():
    *_, gate = gate_for(ALL_CORRECT, {**ALL_CORRECT, "email-020": "billing"})  # difficult, 1/45 = -2.2 pts
    assert gate.passed
    assert any("email-020" in w for w in gate.warnings)


def test_large_pass_rate_drop_blocks():
    worse = {**ALL_CORRECT, "email-020": "billing", "email-021": "billing", "email-022": "billing"}  # -6.7 pts
    *_, gate = gate_for(ALL_CORRECT, worse)
    assert not gate.passed and any("Pass rate dropped 6.7 points" in c for c in gate.critical)
    *_, gate = gate_for(ALL_CORRECT, worse, max_drop=0.10)
    assert gate.passed


def test_classifier_errors_block():
    pr = dict(ALL_CORRECT)
    del pr["email-045"]
    *_, gate = gate_for(ALL_CORRECT, pr)
    assert not gate.passed and any("no valid output" in c and "email-045" in c for c in gate.critical)


def test_critical_difficulty_is_configurable():
    *_, gate = gate_for(ALL_CORRECT, {**ALL_CORRECT, "email-020": "billing"}, critical_difficulties=["difficult"])
    assert not gate.passed


def test_summary_markdown():
    base, pr, diff, gate = gate_for(ALL_CORRECT, {**ALL_CORRECT, "email-001": "general", "email-004": "account"})
    md = build_summary(base, pr, diff, gate, report_url="https://example.invalid/run/1")
    assert md.startswith(COMMENT_MARKER)
    assert "❌ Prompt eval failed" in md
    assert "| `email-001` | easy | billing | billing | general |" in md
    assert "| Pass rate · billing |" in md
    assert "https://example.invalid/run/1" in md


def test_cli_exit_codes_and_files(tmp_path):
    base, pr = run_with(ALL_CORRECT), run_with({**ALL_CORRECT, "email-001": "general"})
    (tmp_path / "baseline.json").write_text(base.model_dump_json(), encoding="utf-8")
    (tmp_path / "pr.json").write_text(pr.model_dump_json(), encoding="utf-8")
    args = [sys.executable, "-m", "email_classifier.ci", "--run", str(tmp_path / "pr.json"),
            "--baseline", str(tmp_path / "baseline.json"), "--summary", str(tmp_path / "summary.md"),
            "--report", str(tmp_path / "report.html")]
    blocked = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
    assert blocked.returncode == 1, blocked.stderr
    assert (tmp_path / "summary.md").exists() and (tmp_path / "report.html").exists()

    (tmp_path / "pr.json").write_text(base.model_dump_json(), encoding="utf-8")
    ok = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
    assert ok.returncode == 0, ok.stderr
