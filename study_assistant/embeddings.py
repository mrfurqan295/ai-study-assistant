"""Turn text into vectors with a local sentence-transformers model. Costs nothing.

An embedding places text in a space where similar meanings sit close together,
so "Which enzyme fixes CO2?" lands near the chunk about RuBisCO even though the
two share almost no words. Retrieval is then a nearest-neighbour search.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

from study_assistant.config import (
    EMBEDDING_PASSAGE_PREFIXES,
    EMBEDDING_QUERY_PREFIXES,
    get_settings,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@cache
def get_model(name: str) -> SentenceTransformer:
    """Load once per process. The first call downloads the model (~90 MB for MiniLM)."""
    # Imported here, not at the top, because it pulls in PyTorch (several
    # seconds). The UI can start, and unit tests can run, without paying that.
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s", name)
    try:
        # From the local cache, without asking the Hugging Face Hub whether
        # the model changed. On a slow connection those checks cost ~105 s on
        # every start, for a model that was already on disk.
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:
        logger.info("%s is not cached yet; downloading it", name)
        return SentenceTransformer(name, device="cpu")


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed passages (chunks) for storage."""
    name = get_settings().embedding_model
    prefix = EMBEDDING_PASSAGE_PREFIXES.get(name, "")
    return _embed([prefix + text for text in texts], name)


def embed_query(text: str) -> list[float]:
    """Embed a search query, adding the instruction prefix the model expects, if any."""
    name = get_settings().embedding_model
    prefix = EMBEDDING_QUERY_PREFIXES.get(name, "")
    return _embed([prefix + text], name)[0]


def _embed(texts: list[str], name: str) -> list[list[float]]:
    if not texts:
        return []
    model = get_model(name)
    warn_if_truncated(model, texts)
    # Normalised vectors have length 1, so cosine similarity is a plain dot
    # product and scores are comparable across queries.
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def warn_if_truncated(model: Any, texts: Sequence[str]) -> int:
    """Log a warning for every text longer than the model can read. Returns the count.

    The model would silently cut these texts short, so part of the chunk would
    never be searchable. Counting with the model's own tokenizer is exact,
    unlike the len(text)/4 estimate the chunker uses.
    """
    limit = int(model.max_seq_length)
    token_counts = [len(ids) for ids in model.tokenizer(list(texts))["input_ids"]]
    too_long = [(i, n) for i, n in enumerate(token_counts) if n > limit]
    for index, count in too_long:
        logger.warning(
            "Text %d is %d tokens but the embedding model reads only %d; the rest is "
            "dropped from its vector. Lower CHUNK_SIZE_TOKENS in .env.",
            index,
            count,
            limit,
        )
    return len(too_long)
