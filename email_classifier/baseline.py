"""The pinned baseline: a confirmed, known-good run that reports compare against.

Stored in evals/baseline.yaml. It changes only when someone confirms a new one
(python -m email_classifier.report --baseline <file> --pin).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel

BASELINE_FILE = Path(__file__).resolve().parent.parent / "evals" / "baseline.yaml"


class PinnedBaseline(BaseModel):
    results_file: str  # file name inside evals/results
    confirmed_at: datetime


def get_pinned_baseline(path: Path = BASELINE_FILE) -> PinnedBaseline | None:
    if not path.exists():
        return None
    return PinnedBaseline.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def pin_baseline(results_file: Path, path: Path = BASELINE_FILE) -> PinnedBaseline:
    pinned = PinnedBaseline(results_file=results_file.name, confirmed_at=datetime.now(timezone.utc))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(pinned.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    return pinned
