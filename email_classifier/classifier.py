"""Classify an email into a category with a one-sentence summary, using Llama 3.1 8B on Ollama."""

from __future__ import annotations

import ollama
from pydantic import ValidationError

from .models import ClassificationResult, EmailClassification, EmailInput, Usage
from .prompts import load_prompt

MODEL = "llama3.1:8b"


class ClassificationError(RuntimeError):
    """The model returned no usable classification."""


def classify_email(
    email: EmailInput | dict,
    *,
    prompt_version: str | None = None,
    client: ollama.Client | None = None,
    model: str = MODEL,
) -> ClassificationResult:
    """Classify one email. Uses the latest prompt in /prompts unless prompt_version is given."""
    email = EmailInput.model_validate(email)
    prompt = load_prompt(prompt_version)
    client = client or ollama.Client()  # http://localhost:11434, or OLLAMA_HOST

    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": email.render()},
        ],
        # Constrains the output to this JSON schema (Ollama structured outputs).
        format=EmailClassification.model_json_schema(),
        # Deterministic output, so the same email and prompt give the same answer.
        options={"temperature": 0},
    )

    content = response.message.content
    try:
        parsed = EmailClassification.model_validate_json(content)
    except ValidationError as exc:
        raise ClassificationError(f"Model output failed validation: {content!r}") from exc

    return ClassificationResult(
        **parsed.model_dump(),
        prompt_version=prompt.version,
        model=model,
        usage=Usage.from_ollama(response),
    )
