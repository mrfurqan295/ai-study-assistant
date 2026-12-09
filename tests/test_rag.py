"""Tests for retrieval, prompt building and citation mapping. No network."""

from __future__ import annotations

import pytest

from study_assistant import rag
from study_assistant.config import get_settings
from study_assistant.schemas import Chunk, Page, RetrievedChunk
from tests.conftest import FakeEmbeddingModel, LlmStub

PAGES = [
    Page(doc_id="doc1", source="bio.pdf", page=1, text="Photosynthesis makes glucose from light."),
    Page(doc_id="doc1", source="bio.pdf", page=2, text="Chlorophyll reflects green light."),
    Page(doc_id="doc1", source="bio.pdf", page=4, text="RuBisCO fixes carbon dioxide."),
]


@pytest.fixture
def indexed(fake_embedder: FakeEmbeddingModel) -> FakeEmbeddingModel:
    rag.index_pages(PAGES)
    return fake_embedder


def _hit(page: int, text: str = "t", similarity: float = 0.8) -> RetrievedChunk:
    chunk = Chunk(doc_id="d", source="s.pdf", page=page, chunk_index=page, text=text)
    return RetrievedChunk(chunk=chunk, similarity=similarity)


# --- indexing ------------------------------------------------------------- #


def test_indexing_reports_pages_and_chunks(fake_embedder: FakeEmbeddingModel) -> None:
    info = rag.index_pages(PAGES)
    assert (info.doc_id, info.source, info.pages, info.chunks) == ("doc1", "bio.pdf", 3, 3)
    assert info.already_indexed is False


def test_indexing_the_same_document_again_embeds_nothing(indexed: FakeEmbeddingModel) -> None:
    embedded_before = len(indexed.encoded)
    info = rag.index_pages(PAGES)
    assert info.already_indexed is True
    assert info.chunks == 3
    assert len(indexed.encoded) == embedded_before


# --- prompt building ------------------------------------------------------- #


def test_context_blocks_are_numbered_with_their_page() -> None:
    context = rag.build_context([_hit(4, "RuBisCO"), _hit(2, "green")])
    assert context == "[1] (p. 4)\nRuBisCO\n\n[2] (p. 2)\ngreen"


def test_prepare_builds_system_history_then_question_with_context(
    indexed: FakeEmbeddingModel,
) -> None:
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    prepared = rag.prepare("Which enzyme fixes carbon dioxide?", "doc1", history=history)

    assert prepared.found
    roles = [m["role"] for m in prepared.messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert "ONLY the numbered context blocks" in prepared.messages[0]["content"]
    final = prepared.messages[-1]["content"]
    assert "Question: Which enzyme fixes carbon dioxide?" in final
    assert "[1] (p. 4)" in final  # the RuBisCO page ranks first


def test_a_custom_system_prompt_replaces_the_default(indexed: FakeEmbeddingModel) -> None:
    prepared = rag.prepare("carbon dioxide", "doc1", system_prompt="Answer like a pirate.")
    assert prepared.messages[0]["content"] == "Answer like a pirate."


def test_weak_matches_skip_the_llm_entirely(
    indexed: FakeEmbeddingModel, stub: LlmStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing close enough: answer not-found for free instead of guessing."""
    monkeypatch.setenv("MIN_SIMILARITY", "0.99")
    get_settings.cache_clear()
    result = rag.answer("Who won the 2018 World Cup?", "doc1")
    assert result.found is False
    assert result.display_text == rag.NOT_FOUND
    assert result.usage is None
    assert stub.calls == []  # the stub has no replies queued: a call would fail


def test_an_unknown_document_is_not_found_without_a_call(
    fake_embedder: FakeEmbeddingModel, stub: LlmStub
) -> None:
    assert rag.answer("anything", "no-such-doc").found is False
    assert stub.calls == []


# --- answers and citations ------------------------------------------------ #


def test_answer_maps_block_numbers_to_pages(indexed: FakeEmbeddingModel, stub: LlmStub) -> None:
    stub.queue(stub.reply("RuBisCO fixes CO2 [1]."))
    result = rag.answer("Which enzyme fixes carbon dioxide?", "doc1")

    assert result.found
    assert result.text == "RuBisCO fixes CO2 [1]."
    assert result.display_text == "RuBisCO fixes CO2 [p. 4]."
    assert [c.chunk.page for c in result.citations] == [4]
    assert result.usage is not None
    assert result.usage.feature == "rag"
    # Grounded answers are short: the cap must be sent.
    assert stub.calls[0]["max_tokens"] == 500


def test_the_model_saying_not_found_is_recognised(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    stub.queue(stub.reply("I couldn’t find that in your material."))
    result = rag.answer("carbon dioxide question", "doc1")
    assert result.found is False
    assert result.citations == []
    assert result.usage is not None  # this time a call was made and paid for


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A [1]. B [2].", [1, 2]),
        ("A [2][1] and again [2].", [2, 1]),
        ("A [1, 3]. B [3,2]", [1, 3, 2]),
        ("No citations here.", []),
        ("A year like [2024] is not a citation.", []),
    ],
)
def test_cited_numbers(text: str, expected: list[int]) -> None:
    assert rag.cited_numbers(text) == expected


def test_render_citations_merges_and_drops_invented_numbers() -> None:
    hits = [_hit(4), _hit(2), _hit(4)]
    assert rag.render_citations("A [1][2].", hits) == "A [p. 4][p. 2]."
    assert rag.render_citations("A [1, 3].", hits) == "A [p. 4]."
    assert rag.render_citations("A [9].", hits) == "A."
    assert rag.render_citations("Founded [2024] [1].", hits) == "Founded [2024] [p. 4]."


def test_an_invented_citation_is_not_listed(indexed: FakeEmbeddingModel, stub: LlmStub) -> None:
    stub.queue(stub.reply("Fact [1]. Made-up fact [7]."))
    result = rag.answer("carbon dioxide", "doc1")
    assert [c.number for c in result.citations] == [1]


def test_video_citations_show_timestamps() -> None:
    chunk = Chunk(doc_id="v", source="yt", page=3, start_time=125, chunk_index=0, text="t")
    hits = [RetrievedChunk(chunk=chunk, similarity=0.9)]
    assert rag.render_citations("Said here [1].", hits) == "Said here [2:05]."


def test_long_history_is_trimmed_to_the_budget(
    indexed: FakeEmbeddingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each old turn is ~150 tokens; a 400-token budget keeps the newest two."""
    monkeypatch.setenv("HISTORY_TOKEN_BUDGET", "400")
    get_settings.cache_clear()
    history = []
    for i in range(5):
        history.append({"role": "user", "content": f"question {i} " + "x" * 400})
        history.append({"role": "assistant", "content": f"answer {i} " + "y" * 180})

    prepared = rag.prepare("Which enzyme fixes carbon dioxide?", "doc1", history=history)

    sent = [m["content"].split()[1] for m in prepared.messages[1:-1]]
    assert sent == ["3", "3", "4", "4"]
    assert prepared.history_dropped == 6
    assert prepared.messages[1]["role"] == "user"
