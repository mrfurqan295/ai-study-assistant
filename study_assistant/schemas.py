"""Pydantic models for data that moves between modules.

More models (Citation, Answer, Flashcard, QuizQuestion) arrive as their
features are built.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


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


def format_location(page: int, start_time: float | None = None) -> str:
    """How a citation names its place in the source: "p. 4" or "12:05"."""
    if start_time is None:
        return f"p. {page}"
    minutes, seconds = divmod(int(start_time), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class Page(BaseModel):
    """One citable unit of a source: a PDF page, a slice of a text file, or a
    time window of a video transcript."""

    doc_id: str
    # File name or video URL, shown next to citations.
    source: str
    # 1-based. For YouTube this is the number of the time window.
    page: int = Field(ge=1)
    # Seconds into the video for YouTube; None for files.
    start_time: float | None = None
    text: str

    @property
    def location(self) -> str:
        return format_location(self.page, self.start_time)


class Chunk(BaseModel):
    """A piece of one page, small enough for the embedding model to read whole.

    It copies its page's metadata, which is what lets an answer built from
    chunks still cite the exact page each sentence came from.
    """

    doc_id: str
    source: str
    page: int = Field(ge=1)
    start_time: float | None = None
    # Position in the whole document, so chunks can be put back in order.
    chunk_index: int = Field(ge=0)
    text: str

    @property
    def id(self) -> str:
        """Stable vector-store id: the same document always gets the same ids."""
        return f"{self.doc_id}-{self.chunk_index:05d}"

    @property
    def location(self) -> str:
        return format_location(self.page, self.start_time)


class RetrievedChunk(BaseModel):
    """A chunk returned by a vector search, with how closely it matched."""

    chunk: Chunk
    # Cosine similarity: 1.0 means the same direction, 0.0 means unrelated.
    similarity: float
