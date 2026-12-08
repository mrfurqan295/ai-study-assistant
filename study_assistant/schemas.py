"""Pydantic models for data that moves between modules.

More models (Page, Chunk, Citation, Answer, Flashcard, QuizQuestion) arrive as
their features are built.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class Usage(BaseModel):
    """What a single LLM call cost: tokens, wall-clock time and money.

    One of these is appended to data/usage_log.jsonl per call. That file is the
    only source of truth for the budget guard and the sidebar totals, so if a
    call is not represented here, it is invisible to both.
    """

    timestamp: datetime
    # Which part of the app made the call: "chat", "summary", "flashcards", ...
    feature: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float
    # True when the provider returned no usage block and the token counts come
    # from the len(text)/4 estimate: a rough guide, not billing truth.
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
