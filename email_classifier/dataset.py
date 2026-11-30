"""Versioned eval datasets in /evals/datasets, validated with Pydantic.

Each file is v<N>.yaml. To change the dataset, copy the latest file to the next
version, edit it, and describe the change in `changelog`; never edit a released version.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import Category

DATASETS_DIR = Path(__file__).resolve().parent.parent / "evals" / "datasets"


class Difficulty(str, Enum):
    EASY = "easy"
    AVERAGE = "average"
    DIFFICULT = "difficult"


class EvalSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^email-\d{3}$")
    email: str = Field(min_length=1)
    output: Category = Field(description="Expected category.")
    alternative_output: Category | None = Field(
        default=None, description="Second acceptable category for ambiguous emails."
    )
    difficulty: Difficulty
    choice: str = Field(min_length=1, description="Why this sample is in the dataset.")

    @field_validator("output", "alternative_output", "difficulty", mode="before")
    @classmethod
    def _lowercase(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _alternative_differs(self) -> EvalSample:
        if self.alternative_output == self.output:
            raise ValueError(f"{self.id}: alternative_output must differ from output")
        return self

    def accepts(self, category: Category | str) -> bool:
        """True if the predicted category matches the expected or the alternative output."""
        category = Category(category)
        return category == self.output or category == self.alternative_output


class EvalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(pattern=r"^v\d+$")
    timestamp: datetime
    changelog: str = Field(min_length=1)
    samples: list[EvalSample] = Field(min_length=1)

    @property
    def number(self) -> int:
        return int(self.version[1:])

    @model_validator(mode="after")
    def _no_duplicates(self) -> EvalDataset:
        for field in ("id", "email"):
            seen = set()
            for sample in self.samples:
                key = getattr(sample, field).strip().lower() if field == "email" else sample.id
                if key in seen:
                    raise ValueError(f"duplicate {field} in dataset {self.version}: {sample.id}")
                seen.add(key)
        return self


def load_dataset_file(path: Path) -> EvalDataset:
    dataset = EvalDataset.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if dataset.version != path.stem:
        raise ValueError(f"{path.name} declares version {dataset.version!r}; the file name must match")
    return dataset


def list_datasets(datasets_dir: Path = DATASETS_DIR) -> list[EvalDataset]:
    """All dataset versions, oldest first."""
    return sorted((load_dataset_file(p) for p in datasets_dir.glob("v*.yaml")), key=lambda d: d.number)


def load_dataset(version: str | None = None, datasets_dir: Path = DATASETS_DIR) -> EvalDataset:
    """Load a dataset by version ID (e.g. "v1"), or the latest one when version is None."""
    if version is not None:
        path = datasets_dir / f"{version}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"No dataset file {path}")
        return load_dataset_file(path)
    datasets = list_datasets(datasets_dir)
    if not datasets:
        raise FileNotFoundError(f"No dataset files in {datasets_dir}")
    return datasets[-1]
