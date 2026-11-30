"""Load versioned system prompts from the /prompts folder."""

from __future__ import annotations

from pathlib import Path

import yaml

from .models import PromptVersion

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt_file(path: Path) -> PromptVersion:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    prompt = PromptVersion.model_validate(data)
    if prompt.version != path.stem:
        raise ValueError(f"{path.name} declares version {prompt.version!r}; the file name must match")
    return prompt


def list_prompts(prompts_dir: Path = PROMPTS_DIR) -> list[PromptVersion]:
    """All prompt versions, oldest first."""
    prompts = [load_prompt_file(p) for p in prompts_dir.glob("v*.yaml")]
    return sorted(prompts, key=lambda p: p.number)


def load_prompt(version: str | None = None, prompts_dir: Path = PROMPTS_DIR) -> PromptVersion:
    """Load a prompt by version ID (e.g. "v1"), or the latest one when version is None."""
    if version is not None:
        path = prompts_dir / f"{version}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"No prompt file {path}")
        return load_prompt_file(path)
    prompts = list_prompts(prompts_dir)
    if not prompts:
        raise FileNotFoundError(f"No prompt files in {prompts_dir}")
    return prompts[-1]
