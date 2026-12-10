"""Shared test fixtures.

No test is allowed to touch the network: the OpenAI client is always replaced
by LlmStub, which returns queued replies and records the parameters it was
called with.
"""

from __future__ import annotations

import re
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from study_assistant import config, embeddings, llm


class _TimeWithoutSleeping:
    """The real time module with sleep removed, for llm.py's namespace only.

    Replacing sleep on the time module itself silences it for the whole
    process, and Streamlit's AppTest uses time.sleep to hand the GIL to the
    thread running the app script. Without that pause the test spins at full
    speed, the app thread is starved, and the run times out - which looks
    exactly like a bug in app.py.
    """

    @staticmethod
    def sleep(_seconds: float) -> None:
        """Return at once instead of waiting out the retry backoff."""

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test a throwaway data dir and a known configuration.

    Environment variables take priority over .env in pydantic-settings, so this
    also keeps a developer's real .env, and real API key, out of the tests.
    """
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("JUDGE_MODEL", "")
    monkeypatch.setenv("BUDGET_WARN_USD", "1.50")
    monkeypatch.setenv("BUDGET_LIMIT_USD", "2.00")
    monkeypatch.setenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "220")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "35")
    monkeypatch.setenv("TOP_K", "6")
    monkeypatch.setenv("MIN_SIMILARITY", "0.3")
    monkeypatch.setenv("HISTORY_TOKEN_BUDGET", "3000")
    # Set, not merely absent: monkeypatch only restores a variable it saw
    # before, so a test that deletes this one and lets app.py set it again
    # would otherwise leak PUBLIC_DEMO=true into every test after it.
    monkeypatch.setenv("PUBLIC_DEMO", "false")
    # Without this the vector store would default to the real data/chroma and
    # tests would write into the developer's own database.
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "data" / "chroma"))

    config.get_settings.cache_clear()
    llm.get_client.cache_clear()
    llm._REJECTED_PARAMS.clear()
    llm._WARNED_UNPRICED.clear()

    # Retries would otherwise make the retry test take seconds. Patch only
    # the name llm.py looks up, never the shared time module.
    monkeypatch.setattr(llm, "time", _TimeWithoutSleeping())


class LlmStub:
    """A stand-in for openai.OpenAI, installed over llm.get_client."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies: list[Any] = []
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self._create))
        )
        monkeypatch.setattr(llm, "get_client", lambda: client)

    def queue(self, *replies: Any) -> LlmStub:
        """Queue replies. An Exception in the queue is raised instead."""
        self._replies.extend(replies)
        return self

    def _create(self, **params: Any) -> Any:
        self.calls.append(params)
        if not self._replies:
            raise AssertionError("the fake client ran out of queued replies")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @staticmethod
    def reply(
        content: str,
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        with_usage: bool = True,
    ) -> SimpleNamespace:
        """A fake non-streaming response."""
        usage = (
            SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            if with_usage
            else None
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
        )

    @staticmethod
    def stream(
        pieces: list[str],
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        with_usage: bool = True,
    ) -> Any:
        """A fake stream: content chunks, then a final usage-only chunk."""
        chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))], usage=None
            )
            for piece in pieces
        ]
        if with_usage:
            chunks.append(
                SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
                    ),
                )
            )
        return iter(chunks)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> LlmStub:
    """A fake LLM client wired into llm.get_client for this test."""
    return LlmStub(monkeypatch)


class FakeEmbeddingModel:
    """Stands in for SentenceTransformer: no download, no PyTorch, instant.

    Each text becomes a hashed bag of its words, so texts that share words get
    similar vectors. Crude, but enough for retrieval tests to mean something.
    """

    dimensions = 64

    def __init__(self, max_seq_length: int = 256) -> None:
        self.max_seq_length = max_seq_length
        self.encoded: list[str] = []

    def tokenizer(self, texts: Sequence[str]) -> dict[str, list[list[str]]]:
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts: Sequence[str], **_kwargs: Any) -> np.ndarray:
        self.encoded.extend(texts)
        rows = []
        for text in texts:
            vector = np.zeros(self.dimensions)
            vector[0] = 0.01  # never an all-zero vector, which has no direction
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vector[zlib.crc32(word.encode()) % self.dimensions] += 1.0
            rows.append(vector / np.linalg.norm(vector))
        return np.array(rows)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbeddingModel:
    """Replace the sentence-transformers model for this test."""
    model = FakeEmbeddingModel()
    monkeypatch.setattr(embeddings, "get_model", lambda _name: model)
    return model
