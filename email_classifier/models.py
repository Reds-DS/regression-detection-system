"""Pydantic models for the email classifier's input, output, and prompt files."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_SUMMARY_CHARS = 300


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class EmailInput(BaseModel):
    """An email to classify."""

    model_config = ConfigDict(str_strip_whitespace=True)

    subject: str = ""
    body: str = Field(min_length=1)
    sender: str | None = None

    def render(self) -> str:
        """Format the email for the model, delimited so it is read as data."""
        parts = []
        if self.sender:
            parts.append(f"<sender>{self.sender}</sender>")
        parts.append(f"<subject>{self.subject}</subject>")
        parts.append(f"<body>\n{self.body}\n</body>")
        return "<email>\n" + "\n".join(parts) + "\n</email>"


class EmailClassification(BaseModel):
    """Classification of one customer email."""

    # Pydantic puts this docstring into the JSON schema sent to the model as structured output.

    category: Category = Field(description="The single best-fitting category.")
    summary: str = Field(description="A one-sentence summary of the email.")

    @field_validator("summary")
    @classmethod
    def _one_sentence(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("summary must not be empty")
        # Counting periods would reject "Mr. Smith ..." or "e.g.", so check shape instead.
        if "\n" in value:
            raise ValueError("summary must be a single sentence, without line breaks")
        if len(value) > MAX_SUMMARY_CHARS:
            raise ValueError(f"summary must be at most {MAX_SUMMARY_CHARS} characters")
        return value


class Usage(BaseModel):
    """Token counts and server-side time reported by Ollama for one request."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    server_duration_s: float | None = None

    @classmethod
    def from_ollama(cls, response) -> Usage:
        total_ns = getattr(response, "total_duration", None)
        return cls(
            input_tokens=getattr(response, "prompt_eval_count", None),
            output_tokens=getattr(response, "eval_count", None),
            server_duration_s=round(total_ns / 1e9, 3) if total_ns else None,
        )


class ClassificationResult(EmailClassification):
    """The classification plus the prompt version, model and usage that produced it."""

    prompt_version: str
    model: str
    usage: Usage = Field(default_factory=Usage)


class PromptVersion(BaseModel):
    """One versioned prompt file in /prompts."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(pattern=r"^v\d+$")
    timestamp: datetime
    system_prompt: str = Field(min_length=1)

    @property
    def number(self) -> int:
        return int(self.version[1:])
