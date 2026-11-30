"""Offline tests: prompt loading, validation, and the classifier with a fake client."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from email_classifier import (
    Category,
    ClassificationError,
    EmailClassification,
    EmailInput,
    classify_email,
    list_prompts,
    load_prompt,
)


class FakeClient:
    """Stands in for ollama.Client: chat() returns a response with message.content."""

    def __init__(self, content: str):
        self.calls = []
        self._content = content

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self._content))


def test_prompt_files_are_valid():
    prompts = list_prompts()
    assert prompts, "expected at least one prompt file"
    assert load_prompt().version == prompts[-1].version
    assert load_prompt("v1").system_prompt.strip()


def test_email_input_requires_body():
    with pytest.raises(ValidationError):
        EmailInput(subject="hi", body="   ")


def test_summary_must_be_one_sentence():
    with pytest.raises(ValidationError):
        EmailClassification(category="billing", summary="First line.\nSecond line.")
    with pytest.raises(ValidationError):
        EmailClassification(category="billing", summary="word " * 100)
    ok = EmailClassification(category="billing", summary="Mr. Smith was charged twice for the Pro plan.")
    assert ok.category is Category.BILLING


def test_invalid_category_rejected():
    with pytest.raises(ValidationError):
        EmailClassification(category="sales", summary="Something.")


def test_classify_email_with_fake_client():
    client = FakeClient('{"category": "account", "summary": "The user cannot reset their password."}')
    result = classify_email({"subject": "Locked out", "body": "Reset link never arrives."}, client=client)

    assert result.category is Category.ACCOUNT
    assert result.prompt_version == load_prompt().version
    assert result.model == "llama3.1:8b"
    call = client.calls[0]
    assert call["model"] == "llama3.1:8b"
    assert call["messages"][0] == {"role": "system", "content": load_prompt().system_prompt}
    assert "Reset link never arrives." in call["messages"][1]["content"]
    assert call["format"] == EmailClassification.model_json_schema()


@pytest.mark.parametrize("content", ["not json", '{"category": "sales", "summary": "x"}', '{"category": "billing"}'])
def test_invalid_model_output_raises(content):
    with pytest.raises(ClassificationError):
        classify_email({"body": "hello"}, client=FakeClient(content))
