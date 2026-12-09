"""Tests for the ChromaDB wrapper, run against a real Chroma in a temp folder."""

from __future__ import annotations

import pytest

from study_assistant import embeddings, vector_store
from study_assistant.config import get_settings
from study_assistant.schemas import Chunk
from tests.conftest import FakeEmbeddingModel

TEXTS = [
    "RuBisCO fixes carbon dioxide in the Calvin cycle",
    "Chlorophyll reflects green light so leaves look green",
    "Photosystem II splits water and releases oxygen",
]


def _chunks(doc_id: str = "doc1", source: str = "notes.pdf") -> list[Chunk]:
    return [
        Chunk(doc_id=doc_id, source=source, page=i + 1, chunk_index=i, text=text)
        for i, text in enumerate(TEXTS)
    ]


def _store(chunks: list[Chunk]) -> None:
    vector_store.add_chunks(chunks, embeddings.embed_texts([c.text for c in chunks]))


@pytest.fixture(autouse=True)
def _embedder(fake_embedder: FakeEmbeddingModel) -> None:
    """Every test here embeds with the fake model."""


def test_search_returns_the_closest_chunk_first_with_its_page() -> None:
    _store(_chunks())
    hits = vector_store.search(
        embeddings.embed_query("why do leaves look green"), doc_id="doc1", top_k=3
    )
    assert hits[0].chunk.page == 2
    assert hits[0].similarity > hits[-1].similarity
    assert all(-1.0 <= h.similarity <= 1.0 for h in hits)


def test_search_only_looks_inside_the_requested_document() -> None:
    _store(_chunks("doc1"))
    _store(_chunks("doc2", source="other.pdf"))
    hits = vector_store.search(embeddings.embed_query("green"), doc_id="doc2", top_k=10)
    assert len(hits) == 3
    assert {h.chunk.doc_id for h in hits} == {"doc2"}


def test_adding_the_same_document_twice_does_not_duplicate_it() -> None:
    _store(_chunks())
    _store(_chunks())
    assert len(vector_store.get_chunks("doc1")) == 3


def test_get_chunks_returns_reading_order() -> None:
    _store(list(reversed(_chunks())))
    assert [c.chunk_index for c in vector_store.get_chunks("doc1")] == [0, 1, 2]


def test_has_list_and_delete_document() -> None:
    _store(_chunks("doc1"))
    _store(_chunks("doc2", source="other.pdf"))
    assert vector_store.has_document("doc1")
    assert vector_store.list_documents() == {"doc1": "notes.pdf", "doc2": "other.pdf"}

    vector_store.delete_document("doc1")
    assert not vector_store.has_document("doc1")
    assert vector_store.list_documents() == {"doc2": "other.pdf"}


def test_video_timestamps_survive_the_round_trip() -> None:
    chunk = Chunk(
        doc_id="vid", source="https://youtu.be/x", page=3, start_time=125.0, chunk_index=0, text="t"
    )
    _store([chunk])
    stored = vector_store.get_chunks("vid")[0]
    assert stored.start_time == 125.0
    assert stored.location == "2:05"
    # Files have no timestamp, and must not come back with one.
    _store(_chunks())
    assert vector_store.get_chunks("doc1")[0].start_time is None


def test_mismatched_vectors_are_refused() -> None:
    with pytest.raises(ValueError, match="3 chunks but 1 embeddings"):
        vector_store.add_chunks(_chunks(), [[0.1] * 64])


def test_collection_name_follows_model_and_chunk_settings() -> None:
    a = vector_store.collection_name("all-MiniLM-L6-v2", 220, 35)
    assert a == "chunks-all-minilm-l6-v2-220-35"
    assert vector_store.collection_name("BAAI/bge-small-en-v1.5", 220, 35) != a
    assert vector_store.collection_name("all-MiniLM-L6-v2", 120, 20) != a


def test_changing_chunk_settings_uses_a_separate_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Old chunks must never be searched with new settings."""
    _store(_chunks())
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "120")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "20")
    get_settings.cache_clear()
    assert not vector_store.has_document("doc1")
