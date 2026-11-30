"""LLM-as-a-judge: rate an email summary from 1 to 5 with a local Ollama model.

The judge is a different model family from the classifier (qwen vs. llama) because
models tend to rate their own writing more generously. Judge prompts are versioned
in evals/judge_prompts, since changing the rubric changes the scores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import ollama
from pydantic import BaseModel, Field, ValidationError

from .models import Usage
from .prompts import load_prompt

JUDGE_MODEL = "qwen2.5:7b-instruct"
JUDGE_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "evals" / "judge_prompts"


class JudgeError(RuntimeError):
    """The judge returned no usable verdict."""


class JudgeVerdict(BaseModel):
    """Rating of one email summary."""

    # Pydantic puts this docstring into the JSON schema sent to the judge.
    # reasoning comes before score so the model reasons before committing to a number.
    reasoning: str = Field(description="Brief justification for the score.")
    score: Literal[1, 2, 3, 4, 5] = Field(description="Summary quality from 1 (bad) to 5 (excellent).")


class JudgeResult(JudgeVerdict):
    judge_model: str
    judge_prompt_version: str
    usage: Usage = Field(default_factory=Usage)


def load_judge_prompt(version: str | None = None):
    return load_prompt(version, prompts_dir=JUDGE_PROMPTS_DIR)


def judge_summary(
    email: str,
    summary: str,
    *,
    prompt_version: str | None = None,
    model: str = JUDGE_MODEL,
    client: ollama.Client | None = None,
) -> JudgeResult:
    prompt = load_judge_prompt(prompt_version)
    client = client or ollama.Client()
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": f"<email>\n{email}\n</email>\n<summary>\n{summary}\n</summary>"},
        ],
        format=JudgeVerdict.model_json_schema(),
        options={"temperature": 0},
    )
    content = response.message.content
    try:
        verdict = JudgeVerdict.model_validate_json(content)
    except ValidationError as exc:
        raise JudgeError(f"Judge output failed validation: {content!r}") from exc
    return JudgeResult(
        **verdict.model_dump(),
        judge_model=model,
        judge_prompt_version=prompt.version,
        usage=Usage.from_ollama(response),
    )
