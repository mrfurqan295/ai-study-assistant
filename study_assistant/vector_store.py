"""ChromaDB wrapper: store chunk vectors with their metadata and search them.

Chroma keeps everything on disk under CHROMA_PATH, so indexed documents
survive an app restart and are not embedded twice.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from functools import cache

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from study_assistant.config import get_settings
from study_assistant.schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

# Chroma rejects very large single writes; a long book can have thousands of chunks.
_WRITE_BATCH = 1000


@cache
def _client(path: str) -> ClientAPI:
    # Chroma's anonymous usage telemetry is on by default; this app sends
    # nothing anywhere that the user did not ask for.
    return chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))


def collection_name(embedding_model: str, size_tokens: int, overlap_tokens: int) -> str:
    """One collection per embedding model and chunk setting.

    Vectors from two different models live in unrelated spaces. Comparing a
    query from one with chunks from the other raises no error, it just returns
    nonsense. Naming the collection after the settings makes that mix-up
    impossible, and changing CHUNK_SIZE_TOKENS simply starts a fresh index.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "-", embedding_model).strip("-").lower()
    return f"chunks-{slug}-{size_tokens}-{overlap_tokens}"[:63]


def get_collection() -> Collection:
    settings = get_settings()
    name = collection_name(
        settings.embedding_model, settings.chunk_size_tokens, settings.chunk_overlap_tokens
    )
    return _client(str(settings.chroma_path)).get_or_create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        # We always pass our own vectors. Without this, Chroma would load its
        # default embedder, which downloads a model of its own.
        embedding_function=None,
    )


def _metadata(chunk: Chunk) -> dict[str, str | int | float]:
    metadata: dict[str, str | int | float] = {
        "doc_id": chunk.doc_id,
        "source": chunk.source,
        "page": chunk.page,
        "chunk_index": chunk.chunk_index,
    }
    # Chroma metadata cannot hold None, so the key is simply absent for files.
    if chunk.start_time is not None:
        metadata["start_time"] = chunk.start_time
    return metadata


def _chunk_from(text: str, metadata: dict) -> Chunk:
    return Chunk(
        doc_id=str(metadata["doc_id"]),
        source=str(metadata["source"]),
        page=int(metadata["page"]),
        start_time=metadata.get("start_time"),
        chunk_index=int(metadata["chunk_index"]),
        text=text,
    )


def add_chunks(chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
    """Store chunks with their vectors. Upsert, so re-adding a document is harmless."""
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    collection = get_collection()
    for start in range(0, len(chunks), _WRITE_BATCH):
        batch = chunks[start : start + _WRITE_BATCH]
        collection.upsert(
            ids=[c.id for c in batch],
            embeddings=[list(e) for e in embeddings[start : start + _WRITE_BATCH]],
            documents=[c.text for c in batch],
            metadatas=[_metadata(c) for c in batch],
        )
    logger.info("Stored %d chunks in %s", len(chunks), collection.name)


def search(query_embedding: Sequence[float], *, doc_id: str, top_k: int) -> list[RetrievedChunk]:
    """The top_k chunks of one document closest to the query, best first."""
    result = get_collection().query(
        query_embeddings=[list(query_embedding)],
        n_results=top_k,
        # Filter by document so a question about one upload is never answered
        # from another.
        where={"doc_id": doc_id},
        include=["documents", "metadatas", "distances"],
    )
    documents = (result["documents"] or [[]])[0]
    metadatas = (result["metadatas"] or [[]])[0]
    distances = (result["distances"] or [[]])[0]
    return [
        # Chroma reports cosine *distance*, which is 1 - cosine similarity.
        RetrievedChunk(chunk=_chunk_from(text, dict(meta)), similarity=1.0 - float(distance))
        for text, meta, distance in zip(documents, metadatas, distances, strict=True)
    ]


def get_chunks(doc_id: str) -> list[Chunk]:
    """All chunks of a document in reading order (for summaries, flashcards, quizzes)."""
    result = get_collection().get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    chunks = [
        _chunk_from(text, dict(meta))
        for text, meta in zip(result["documents"] or [], result["metadatas"] or [], strict=True)
    ]
    return sorted(chunks, key=lambda c: c.chunk_index)


def has_document(doc_id: str) -> bool:
    result = get_collection().get(where={"doc_id": doc_id}, limit=1, include=[])
    return bool(result["ids"])


def delete_document(doc_id: str) -> None:
    get_collection().delete(where={"doc_id": doc_id})
    logger.info("Deleted document %s", doc_id)


def list_documents() -> dict[str, str]:
    """doc_id -> source name for every indexed document."""
    result = get_collection().get(include=["metadatas"])
    return {str(meta["doc_id"]): str(meta["source"]) for meta in result["metadatas"] or []}
