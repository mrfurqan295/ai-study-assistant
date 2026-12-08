"""Prompt templates.

The .txt files next to this module are the prompts. Keeping them out of Python
makes them easy to read, diff and tune without touching logic, which matters
because prompt wording is the thing that changes most often in this project.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


@cache
def load_prompt(name: str) -> str:
    """Read prompts/<name>.txt. Cached: prompt files do not change at runtime."""
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.is_file():
        available = sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))
        raise FileNotFoundError(f"No prompt named {name!r}. Available: {available}")
    return path.read_text(encoding="utf-8").strip()


def render_prompt(name: str, **values: str) -> str:
    """Load a prompt and fill in its {placeholders}.

    Uses str.replace rather than str.format because prompts contain literal
    JSON braces, which format() would try to interpret as fields.
    """
    text = load_prompt(name)
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text
