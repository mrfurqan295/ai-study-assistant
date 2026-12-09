"""Tests for the embedding wrapper: prefixes and the truncation guard."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
import pytest

from study_assistant import embeddings
from study_assistant.config import get_settings
from tests.conftest import FakeEmbeddingModel


def test_vectors_are_normalised(fake_embedder: FakeEmbeddingModel) -> None:
    vectors = embeddings.embed_texts(["light reactions", "calvin cycle"])
    assert len(vectors) == 2
    assert all(abs(np.linalg.norm(v) - 1.0) < 1e-6 for v in vectors)


def test_no_texts_means_no_model_call(fake_embedder: FakeEmbeddingModel) -> None:
    assert embeddings.embed_texts([]) == []
    assert fake_embedder.encoded == []


def test_minilm_gets_no_prefixes(fake_embedder: FakeEmbeddingModel) -> None:
    embeddings.embed_query("why are leaves green")
    embeddings.embed_texts(["chlorophyll reflects green"])
    assert fake_embedder.encoded == ["why are leaves green", "chlorophyll reflects green"]


def test_bge_queries_get_their_instruction_but_passages_do_not(
    fake_embedder: FakeEmbeddingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The easy-to-forget detail that makes bge retrieval quietly worse."""
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    get_settings.cache_clear()
    embeddings.embed_query("why are leaves green")
    embeddings.embed_texts(["chlorophyll reflects green"])
    assert fake_embedder.encoded[0].startswith("Represent this sentence")
    assert fake_embedder.encoded[1] == "chlorophyll reflects green"


def test_e5_prefixes_both_queries_and_passages(
    fake_embedder: FakeEmbeddingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")
    get_settings.cache_clear()
    embeddings.embed_query("q")
    embeddings.embed_texts(["p"])
    assert fake_embedder.encoded == ["query: q", "passage: p"]


def test_texts_longer_than_the_model_reads_are_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = FakeEmbeddingModel(max_seq_length=5)
    with caplog.at_level(logging.WARNING, logger="study_assistant.embeddings"):
        count = embeddings.warn_if_truncated(model, ["one two three", "a b c d e f g h"])
    assert count == 1
    assert "8 tokens but the embedding model reads only 5" in caplog.text


def test_texts_within_the_limit_are_quiet(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="study_assistant.embeddings"):
        assert embeddings.warn_if_truncated(FakeEmbeddingModel(), ["short text"]) == 0
    assert caplog.text == ""


# --- loading the model -------------------------------------------------------- #


class _RecordingLoader:
    """Stands in for SentenceTransformer; optionally behaves as if not cached."""

    def __init__(self, cached: bool) -> None:
        self.cached = cached
        self.calls: list[dict] = []

    def __call__(self, name: str, **kwargs: object) -> str:
        self.calls.append(kwargs)
        if kwargs.get("local_files_only") and not self.cached:
            raise OSError("couldn't find them in the cached files")
        return f"model:{name}"


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> Iterator[_RecordingLoader]:
    """A fake sentence_transformers module, so these tests never import PyTorch."""
    import sys
    from types import SimpleNamespace

    fake = _RecordingLoader(cached=True)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=fake)
    )
    embeddings.get_model.cache_clear()
    yield fake
    embeddings.get_model.cache_clear()


def test_a_cached_model_loads_without_asking_the_hub(loader: _RecordingLoader) -> None:
    assert embeddings.get_model("all-MiniLM-L6-v2") == "model:all-MiniLM-L6-v2"
    assert loader.calls == [{"device": "cpu", "local_files_only": True}]


def test_a_model_not_cached_yet_is_downloaded(loader: _RecordingLoader) -> None:
    loader.cached = False
    assert embeddings.get_model("BAAI/bge-small-en-v1.5") == "model:BAAI/bge-small-en-v1.5"
    assert loader.calls == [{"device": "cpu", "local_files_only": True}, {"device": "cpu"}]
