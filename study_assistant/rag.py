"""Retrieval-augmented generation: find the relevant chunks, then answer from them.

    question -> embed -> top-k chunks of this document -> numbered context
    blocks -> LLM answers only from those blocks and cites them as [n]
    -> [n] becomes a page reference the student can check.

The model is never asked to remember the document. It is handed the few
passages that matter and told to stay inside them, which is what makes the
citations trustworthy and the "not found" answer possible.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from pydantic import BaseModel

from study_assistant import embeddings, llm, memory, vector_store
from study_assistant.chunking import chunk_pages
from study_assistant.config import get_settings
from study_assistant.prompts import load_prompt, render_prompt
from study_assistant.schemas import Answer, Citation, Page, RetrievedChunk, Usage

logger = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find that in your material."

# [3]  or  [1, 2]  or  [1,2,5]. One or two digits only: there are never more
# than TOP_K blocks, and a year such as [2024] in an answer is not a citation.
_CITATION = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


class DocumentInfo(BaseModel):
    """What indexing a document produced."""

    doc_id: str
    source: str
    pages: int
    chunks: int
    # True when the same file was indexed before and nothing was re-embedded.
    already_indexed: bool = False


class PreparedQuestion(BaseModel):
    """Everything decided before the LLM is called."""

    question: str
    retrieved: list[RetrievedChunk]
    # Empty when found is False: there is nothing worth sending.
    messages: list[dict[str, str]]
    # False when even the best chunk scored below MIN_SIMILARITY.
    found: bool
    # Earlier messages left out to stay under HISTORY_TOKEN_BUDGET.
    history_dropped: int = 0

    @property
    def best_similarity(self) -> float:
        return self.retrieved[0].similarity if self.retrieved else 0.0


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #


def index_pages(pages: list[Page]) -> DocumentInfo:
    """Chunk, embed and store a document, unless it is already stored."""
    if not pages:
        raise ValueError("nothing to index")
    doc_id, source = pages[0].doc_id, pages[0].source
    if vector_store.has_document(doc_id):
        stored = vector_store.get_chunks(doc_id)
        logger.info("%s is already indexed (%d chunks)", source, len(stored))
        return DocumentInfo(
            doc_id=doc_id,
            source=source,
            pages=len({c.page for c in stored}),
            chunks=len(stored),
            already_indexed=True,
        )

    chunks = chunk_pages(pages)
    vector_store.add_chunks(chunks, embeddings.embed_texts([c.text for c in chunks]))
    return DocumentInfo(doc_id=doc_id, source=source, pages=len(pages), chunks=len(chunks))


# --------------------------------------------------------------------------- #
# Retrieval and prompt building
# --------------------------------------------------------------------------- #


def retrieve(question: str, doc_id: str, top_k: int | None = None) -> list[RetrievedChunk]:
    top_k = top_k or get_settings().top_k
    return vector_store.search(embeddings.embed_query(question), doc_id=doc_id, top_k=top_k)


def build_context(retrieved: Sequence[RetrievedChunk]) -> str:
    """Numbered blocks: '[1] (p. 4)' then the chunk text.

    The model cites the number; we know which page each number stands for.
    Asking the model to cite pages directly would invite it to invent them.
    """
    return "\n\n".join(
        f"[{n}] ({hit.chunk.location})\n{hit.chunk.text}" for n, hit in enumerate(retrieved, 1)
    )


def prepare(
    question: str,
    doc_id: str,
    *,
    history: Sequence[dict[str, str]] = (),
    system_prompt: str | None = None,
) -> PreparedQuestion:
    """Retrieve, apply the similarity threshold, and build the messages."""
    retrieved = retrieve(question, doc_id)
    settings = get_settings()
    threshold = settings.min_similarity
    if not retrieved or retrieved[0].similarity < threshold:
        # Nothing in the material is close to the question. Calling the model
        # anyway would cost money and invite an answer from its own memory.
        logger.info(
            "Best similarity %.3f is below %.2f; answering not-found without the LLM",
            retrieved[0].similarity if retrieved else 0.0,
            threshold,
        )
        return PreparedQuestion(question=question, retrieved=retrieved, messages=[], found=False)

    # Retrieval used only the new question; history just lets the model
    # follow a conversation ("and why is that?"), trimmed to the budget.
    kept = memory.trim_history(
        [{"role": m["role"], "content": m["content"]} for m in history],
        settings.history_token_budget,
    )
    if len(kept) < len(history):
        logger.info("Left out %d older messages of chat history", len(history) - len(kept))
    messages = [
        {"role": "system", "content": system_prompt or load_prompt("rag_system")},
        *kept,
        {
            "role": "user",
            "content": render_prompt(
                "rag_user", question=question, context=build_context(retrieved)
            ),
        },
    ]
    return PreparedQuestion(
        question=question,
        retrieved=retrieved,
        messages=messages,
        found=True,
        history_dropped=len(history) - len(kept),
    )


# --------------------------------------------------------------------------- #
# Turning a reply into a cited answer
# --------------------------------------------------------------------------- #


def is_not_found(text: str) -> bool:
    normalised = text.lower().replace("’", "'")
    return "couldn't find that in your material" in normalised


def cited_numbers(text: str) -> list[int]:
    """Block numbers the reply cites, in order of first mention."""
    numbers: list[int] = []
    for match in _CITATION.finditer(text):
        for part in match.group(1).split(","):
            number = int(part)
            if number not in numbers:
                numbers.append(number)
    return numbers


def render_citations(text: str, retrieved: Sequence[RetrievedChunk]) -> str:
    """Replace [n] with the page it stands for, e.g. [2] -> [p. 4].

    A number with no matching block (the model made it up) is removed rather
    than shown as a reference to nothing.
    """

    def replace(match: re.Match[str]) -> str:
        locations = []
        for part in match.group(1).split(","):
            number = int(part)
            if 1 <= number <= len(retrieved):
                location = retrieved[number - 1].chunk.location
                if location not in locations:
                    locations.append(location)
        return f"[{', '.join(locations)}]" if locations else ""

    rendered = _CITATION.sub(replace, text)
    # A removed citation leaves "fact ." behind; close the gap.
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", rendered)


def finalize(text: str, prepared: PreparedQuestion, usage: Usage | None) -> Answer:
    """Build the Answer from the model's reply."""
    if is_not_found(text):
        return Answer(
            text=text,
            display_text=NOT_FOUND,
            found=False,
            retrieved=prepared.retrieved,
            usage=usage,
        )
    citations = []
    for number in cited_numbers(text):
        if 1 <= number <= len(prepared.retrieved):
            hit = prepared.retrieved[number - 1]
            citations.append(Citation(number=number, chunk=hit.chunk, similarity=hit.similarity))
        else:
            logger.warning(
                "The answer cites [%d] but only %d blocks were given",
                number,
                len(prepared.retrieved),
            )
    return Answer(
        text=text,
        display_text=render_citations(text, prepared.retrieved),
        found=True,
        citations=citations,
        retrieved=prepared.retrieved,
        usage=usage,
    )


def not_found_answer(prepared: PreparedQuestion) -> Answer:
    """The answer when retrieval found nothing relevant. No LLM call, no cost."""
    return Answer(text=NOT_FOUND, display_text=NOT_FOUND, found=False, retrieved=prepared.retrieved)


def answer(
    question: str,
    doc_id: str,
    *,
    history: Sequence[dict[str, str]] = (),
    feature: str = "rag",
    model: str | None = None,
    temperature: float | None = 0.2,
    max_tokens: int = 500,
) -> Answer:
    """Answer in one non-streaming call. The UI streams instead; evals use this."""
    prepared = prepare(question, doc_id, history=history)
    if not prepared.found:
        return not_found_answer(prepared)
    text, usage = llm.chat(
        prepared.messages,
        feature=feature,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return finalize(text, prepared, usage)
