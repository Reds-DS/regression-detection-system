from collections import Counter

import pytest
from pydantic import ValidationError

from email_classifier.dataset import EvalDataset, EvalSample, list_datasets, load_dataset

SAMPLE = {
    "id": "email-001",
    "email": "I was charged twice.",
    "output": "Billing",
    "difficulty": "Easy",
    "choice": "simple example",
}


def test_all_dataset_versions_load():
    datasets = list_datasets()
    assert datasets
    assert load_dataset().version == datasets[-1].version


def test_v1_contents():
    ds = load_dataset("v1")
    assert len(ds.samples) == 45
    assert Counter(s.difficulty.value for s in ds.samples) == {"easy": 11, "average": 8, "difficult": 26}
    assert sum(s.alternative_output is not None for s in ds.samples) == 7


def test_v2_is_v1_plus_20_long_emails():
    v1, v2 = load_dataset("v1"), load_dataset("v2")
    assert v2.samples[:45] == v1.samples  # v1 part unchanged
    added = v2.samples[45:]
    assert [s.id for s in added] == [f"email-{n:03d}" for n in range(46, 66)]
    assert all(s.difficulty.value == "difficult" and s.alternative_output is None for s in added)
    assert Counter(s.output.value for s in added) == {"billing": 5, "technical": 5, "account": 5, "general": 5}


def test_labels_are_normalized():
    s = EvalSample.model_validate(SAMPLE)
    assert s.output.value == "billing" and s.difficulty.value == "easy"


def test_unknown_category_rejected():
    with pytest.raises(ValidationError):
        EvalSample.model_validate({**SAMPLE, "output": "Unknown"})


def test_alternative_must_differ():
    with pytest.raises(ValidationError):
        EvalSample.model_validate({**SAMPLE, "alternative_output": "billing"})


def test_accepts_alternative():
    s = EvalSample.model_validate({**SAMPLE, "alternative_output": "account"})
    assert s.accepts("billing") and s.accepts("account") and not s.accepts("general")


def test_duplicate_emails_rejected():
    with pytest.raises(ValidationError):
        EvalDataset.model_validate({
            "version": "v9", "timestamp": "2026-11-30T00:00:00Z", "changelog": "x",
            "samples": [SAMPLE, {**SAMPLE, "id": "email-002"}],
        })
