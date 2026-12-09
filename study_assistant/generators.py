"""Summaries, flashcards and quizzes built from a document's chunks.

These features read the whole document rather than the top-k chunks, so the
risk here is size, not relevance. Two guards keep the cost bounded:

- Summaries use map-reduce once a document is too long for one call: each
  group of chunks is condensed separately (map), then the notes are combined
  into the final summary (reduce).
- Flashcards and quizzes send at most MAX_SOURCE_TOKENS of the document,
  picking chunks evenly across it when it is longer.
"""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from study_assistant import llm, vector_store
from study_assistant.prompts import load_prompt, render_prompt
from study_assistant.schemas import Chunk, FlashcardSet, Quiz, QuizQuestion, Summary, Usage

logger = logging.getLogger(__name__)

# Up to this size a summary is a single call (~$0.001 on gpt-4o-mini).
SINGLE_PASS_TOKENS = 6000
# Size of each group in the map step of a longer document.
MAP_GROUP_TOKENS = 3000
# Flashcards and quizzes look at no more than this much of the document.
# About $0.002 of input on gpt-4o-mini per click.
MAX_SOURCE_TOKENS = 12000


class EmptyDocumentError(ValueError):
    """The document has no chunks (deleted, or never indexed)."""


# --------------------------------------------------------------------------- #
# Building the source text
# --------------------------------------------------------------------------- #


def load_chunks(doc_id: str) -> list[Chunk]:
    chunks = vector_store.get_chunks(doc_id)
    if not chunks:
        raise EmptyDocumentError("This document has no indexed text. Upload it again.")
    return chunks


def format_chunks(chunks: Sequence[Chunk]) -> str:
    """Each chunk under its location label, e.g. '[p. 3]'.

    Neighbouring chunks overlap by about 15%, so some sentences appear twice.
    That costs a few tokens and does not confuse the model; de-duplicating
    the overlap is possible but not worth the code yet.
    """
    return "\n\n".join(f"[{chunk.location}]\n{chunk.text}" for chunk in chunks)


def select_evenly(chunks: Sequence[Chunk], max_tokens: int) -> list[Chunk]:
    """All chunks if they fit, otherwise a spread from start to end that fits.

    Taking only the first N chunks would quiz the student on chapter 1 alone.
    """
    total = sum(llm.estimate_tokens(c.text) for c in chunks)
    if total <= max_tokens:
        return list(chunks)
    keep = max(1, int(len(chunks) * max_tokens / total))
    step = len(chunks) / keep
    picked = [chunks[int(i * step)] for i in range(keep)]
    logger.info("Document is ~%d tokens; using %d of %d chunks", total, keep, len(chunks))
    return picked


def group_by_tokens(chunks: Sequence[Chunk], max_tokens: int) -> list[list[Chunk]]:
    """Consecutive groups of chunks of at most ~max_tokens each."""
    groups: list[list[Chunk]] = []
    current: list[Chunk] = []
    size = 0
    for chunk in chunks:
        tokens = llm.estimate_tokens(chunk.text)
        if current and size + tokens > max_tokens:
            groups.append(current)
            current, size = [], 0
        current.append(chunk)
        size += tokens
    if current:
        groups.append(current)
    return groups


def total_usage(usages: Sequence[Usage]) -> Usage:
    """Several calls added up into one Usage, for a single line in the UI.

    Named after the last call, which for map-reduce is the final "summary".
    """
    return Usage(
        timestamp=datetime.now(UTC),
        feature=usages[-1].feature if usages else "",
        model=usages[-1].model if usages else "",
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        latency_ms=sum(u.latency_ms for u in usages),
        cost_usd=sum(u.cost_usd for u in usages),
        estimated=any(u.estimated for u in usages),
    )


def _label_key(label: str) -> str:
    """'[p.3]', 'P. 3' and 'p. 3' all compare equal."""
    return re.sub(r"[\s\[\]()]", "", label).lower()


def known_location(label: str | None, chunks: Sequence[Chunk]) -> str | None:
    """The document's own label for a location the model cites, or None.

    A model asked to echo a label sometimes invents one. A page reference that
    does not exist is worse than none, because the student goes looking for it.
    """
    if not label:
        return None
    labels = {_label_key(c.location): c.location for c in chunks}
    return labels.get(_label_key(label))


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #


def summarize(doc_id: str, *, model: str | None = None) -> tuple[Summary, list[Usage]]:
    """Short and detailed summary. Returns every call's Usage (one, or map + reduce)."""
    chunks = load_chunks(doc_id)
    usages: list[Usage] = []
    total = sum(llm.estimate_tokens(c.text) for c in chunks)

    if total <= SINGLE_PASS_TOKENS:
        material = format_chunks(chunks)
    else:
        # Map: condense each group on its own. Each call sees ~3,000 tokens,
        # however long the document is.
        notes = []
        groups = group_by_tokens(chunks, MAP_GROUP_TOKENS)
        logger.info("Summarising %d chunks in %d map groups", len(chunks), len(groups))
        for group in groups:
            text, usage = llm.chat(
                [
                    {"role": "system", "content": load_prompt("summary_map")},
                    {"role": "user", "content": format_chunks(group)},
                ],
                feature="summary-map",
                model=model,
                temperature=0.2,
                max_tokens=500,
            )
            notes.append(text)
            usages.append(usage)
        # Reduce: the notes keep their (p. N) references, so the final summary
        # can still point at pages.
        material = "\n\n".join(notes)

    summary, usage = llm.generate_structured(
        Summary,
        feature="summary",
        system=load_prompt("summary"),
        user=material,
        model=model,
        temperature=0.2,
        max_tokens=1200,
    )
    usages.append(usage)
    return summary, usages


# --------------------------------------------------------------------------- #
# Flashcards and quiz
# --------------------------------------------------------------------------- #


def make_flashcards(
    doc_id: str, count: int = 10, *, model: str | None = None
) -> tuple[FlashcardSet, Usage]:
    chunks = select_evenly(load_chunks(doc_id), MAX_SOURCE_TOKENS)
    cards, usage = llm.generate_structured(
        FlashcardSet,
        feature="flashcards",
        system=render_prompt("flashcards", count=str(count)),
        user=format_chunks(chunks),
        model=model,
        temperature=0.3,
        # ~60 tokens of JSON per card, plus room.
        max_tokens=min(4000, 200 + 90 * count),
    )
    cards.cards = cards.cards[:count]
    for card in cards.cards:
        card.location = known_location(card.location, chunks)
    return cards, usage


def make_quiz(
    doc_id: str,
    count: int = 5,
    *,
    model: str | None = None,
    rng: random.Random | None = None,
) -> tuple[Quiz, Usage]:
    chunks = select_evenly(load_chunks(doc_id), MAX_SOURCE_TOKENS)
    quiz, usage = llm.generate_structured(
        Quiz,
        feature="quiz",
        system=render_prompt("quiz", count=str(count)),
        user=format_chunks(chunks),
        model=model,
        temperature=0.3,
        # ~150 tokens of JSON per question, plus room.
        max_tokens=min(4000, 200 + 200 * count),
    )
    quiz.questions = quiz.questions[:count]
    rng = rng or random.Random()
    for question in quiz.questions:
        question.location = known_location(question.location, chunks)
        shuffle_options(question, rng)
    return quiz, usage


def shuffle_options(question: QuizQuestion, rng: random.Random) -> None:
    """Move the correct option to a random slot.

    Models tend to put the right answer in the same position again and again,
    which a student learns to exploit instead of learning the material.
    """
    correct = question.answer
    rng.shuffle(question.options)
    question.answer_index = question.options.index(correct)
