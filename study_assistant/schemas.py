"""Pydantic models for data that moves between modules.

Models with Field descriptions are sent to the LLM as a JSON Schema by
llm.generate_structured(), so those descriptions are instructions too.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, model_validator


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


class Citation(BaseModel):
    """A context block the answer actually cited, by its [n] number."""

    number: int
    chunk: Chunk
    similarity: float


class Answer(BaseModel):
    """A grounded answer plus everything needed to show where it came from."""

    # The model's reply as written, with [n] block numbers.
    text: str
    # The same reply with [n] turned into page references such as [p. 4].
    display_text: str
    # False when the material did not contain the answer.
    found: bool
    citations: list[Citation] = []
    # Every chunk that was put in front of the model, cited or not.
    retrieved: list[RetrievedChunk] = []
    # None when no LLM call was made (nothing relevant was retrieved).
    usage: Usage | None = None


# --------------------------------------------------------------------------- #
# Generated study material (structured output)
# --------------------------------------------------------------------------- #


class Summary(BaseModel):
    short: str = Field(description="3 to 5 sentences of plain prose: the big picture.")
    detailed: str = Field(
        description=(
            "Markdown: short ### topic headings with bullet points under each, covering every "
            "main idea, key term, number and name. End each bullet with its block label, "
            "like (p. 3) or (12:05)."
        )
    )


class Flashcard(BaseModel):
    front: str = Field(description="A question or a key term. Short.")
    back: str = Field(description="The answer, at most two sentences.")
    location: str | None = Field(
        default=None,
        description="Label of the block this card comes from, as written in its brackets: "
        "'p. 3' or '12:05'.",
    )


class FlashcardSet(BaseModel):
    cards: list[Flashcard] = Field(min_length=1)


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(
        min_length=4, max_length=4, description="Exactly 4 answer options, one of them correct."
    )
    answer_index: int = Field(ge=0, le=3, description="0-based index of the correct option.")
    explanation: str = Field(description="One or two sentences on why the answer is right.")
    location: str | None = Field(
        default=None,
        description="Label of the block the question comes from, as written in its brackets: "
        "'p. 3' or '12:05'.",
    )

    @model_validator(mode="after")
    def _options_are_distinct(self) -> QuizQuestion:
        # Two identical options would make a question unanswerable. Raising
        # here sends the error back to the model for one retry.
        if len({o.strip().lower() for o in self.options}) != len(self.options):
            raise ValueError("the 4 options must all be different")
        return self

    @property
    def answer(self) -> str:
        return self.options[self.answer_index]


class Quiz(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=1)
